"""Task-aware tool-result offloading for oversized Strands tool outputs."""

from __future__ import annotations

from custom_agents._ports import TURN_CONTEXT_PORT
from collections import OrderedDict
import hashlib
import json
import logging
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

from access_catalog.tool_use_unwrap import unwrap_tool_use
from strands.hooks import AfterToolCallEvent, HookRegistry

from custom_agents._ports import TOOL_CALL_SCOPE_PORT

from custom_agents.structured_llm_messages import ModelWorkerTurnDecision
from custom_agents.token_estimation import (
    count_message_tokens,
    count_text_tokens,
    truncate_to_token_budget,
)
from custom_agents.turn_provenance import UNSAVED_RESULT_STATUS, classify_tool_call
from custom_agents.tool_result_hygiene import (
    DEFAULT_MAX_HYGIENE_PAYLOAD_RATIO,
    DEFAULT_PRESERVE_HEAD_TOKENS,
    DEFAULT_PRESERVE_TAIL_TOKENS,
    EAGER_HYGIENE_EXEMPT_TOOLS,
    READ_SAVED_RESULT_HINT,
    SAVED_RESULT_MESSAGE,
    build_hygiene_replacement_payload,
    classify_tool_result_text,
    positive_int,
    serialize_hygiene_replacement_payload,
)
from custom_agents.tool_result_json import build_json_outline, summarize_json_text
from storage.artifact_repository import (
    ArtifactRepository,
    REF_KIND_TASK,
    RETENTION_TASK,
)

logger = logging.getLogger(__name__)

# The end's share of a preview: errors and totals are often in the last lines.
PREVIEW_TAIL_SHARE = 0.4
# What a result that could not be saved keeps: more than the preview of a saved
# one, because the rest is lost, with room under the limit for the other fields.
UNSAVED_PREVIEW_SHARE = 0.5
# Blocks no preview can stand in for, so they stay in the result; they do not count toward the text limit.
_MEDIA_BLOCK_KEYS = ("image", "document")
# What the hint and the count of unlisted parts take next to ``saved_parts``.
_SAVED_PARTS_NOTE_TOKENS = 120

STRUCTURED_OUTPUT_TOOL_NAMES = {
    "ModelAgentTurnDecision",
    ModelWorkerTurnDecision.__name__,
    "StructuredAgentTurnDecision",
}


@dataclass
class ToolResultOffloaderConfig:
    enabled: bool = True
    max_tokens_per_call: Optional[int] = 6250
    preview_tokens: int = 1000
    preserve_original_status: bool = True
    offload_text_blocks: bool = True
    offload_json_blocks: bool = True
    offload_binary_blocks: bool = True
    hygiene_enabled: bool = True
    filters: Optional[Dict[str, Dict[str, Any]]] = None
    preserve_head_tokens: int = DEFAULT_PRESERVE_HEAD_TOKENS
    preserve_tail_tokens: int = DEFAULT_PRESERVE_TAIL_TOKENS
    max_hygiene_payload_ratio: float = DEFAULT_MAX_HYGIENE_PAYLOAD_RATIO
    hygiene_exempt_tools: frozenset[str] = field(default_factory=lambda: EAGER_HYGIENE_EXEMPT_TOOLS)


class TaskAwareWorkspaceStorage:
    """Storage for offloaded tool-result blocks and manifests in state/tool_results."""

    def __init__(
        self,
        *,
        artifact_root: Union[str, Path],
        task_manager: Any = None,
        team_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        named_agent_type: Optional[str] = None,
        artifact_repository: Optional[ArtifactRepository] = None,
        logger_: Optional[logging.Logger] = None,
    ) -> None:
        self.artifact_root = Path(artifact_root).expanduser().resolve()
        self.task_manager = task_manager
        self.team_id = team_id
        self.agent_id = agent_id
        self.named_agent_type = named_agent_type
        self.artifact_repository = artifact_repository
        self.logger = logger_ or logger

    def store_result(
        self,
        *,
        result: Any,
        event: AfterToolCallEvent,
        tool_name: str,
        result_tokens: int,
        result_text: str,
        max_tokens_per_call: int,
        preview_tokens: int,
        replacement_status: Literal["success", "error"],
    ) -> Dict[str, Any]:
        tool_use_id = str(event.tool_use.get("toolUseId") or self._value_from_result(result, "toolUseId") or "tool")
        original_status = self._value_from_result(result, "status")
        stored = self.write_artifact(
            result=result,
            identity=self._identity(event),
            tool_name=tool_name,
            tool_use_id=tool_use_id,
            reason="max_tool_result_tokens_per_call_exceeded",
            details={
                "original_status": original_status,
                "replacement_status": replacement_status,
                "original_tokens": result_tokens,
                "original_chars": len(result_text),
                "max_tool_result_tokens_per_call": max_tokens_per_call,
                "preview_tokens": preview_tokens,
            },
        )
        return {**stored, "original_status": original_status}

    def plan_artifact_location(
        self,
        *,
        result: Any,
        identity: Dict[str, Any],
        tool_name: str,
        tool_use_id: str,
    ) -> tuple[Path, Path]:
        """Compute the exact ``(artifact_dir, manifest_path)`` without writing to disk."""

        digest = hashlib.sha256(
            _safe_json_dumps(result).encode("utf-8", errors="surrogatepass")
        ).hexdigest()[:16]
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        task_slug = _safe_slug(str(identity.get("task_id") or "no_active_task"))
        stem = f"{timestamp}_{_safe_slug(tool_use_id)}_{_safe_slug(tool_name)}_{digest}"
        artifact_root = self.artifact_root / task_slug / stem
        return artifact_root, artifact_root / "manifest.json"

    def write_artifact(
        self,
        *,
        result: Any,
        identity: Dict[str, Any],
        tool_name: str,
        tool_use_id: str,
        reason: str,
        details: Dict[str, Any],
        artifact_root_override: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Save one tool result as a manifest folder that inspect_tool_result_artifact opens.

        Every saved tool result uses this one format (the per-call offloader
        and the inner-loop context manager alike): a folder per result with
        ``manifest.json`` naming its agent, team and task (the inspect tool's
        ownership check) and one file per content block.
        """

        if artifact_root_override is not None:
            artifact_root = artifact_root_override
            manifest_path = artifact_root / "manifest.json"
        else:
            artifact_root, manifest_path = self.plan_artifact_location(
                result=result,
                identity=identity,
                tool_name=tool_name,
                tool_use_id=tool_use_id,
            )
        artifact_root.mkdir(parents=True, exist_ok=True)

        blocks = self._write_blocks(artifact_root, result)
        provenance_meta: Dict[str, Any] = {}
        if (
            "external_content_tainted" not in details
            and tool_name in ("search_past_threads", "get_conversation_turns", "recall_topic_history")
        ):
            is_tainted, taint_sources = classify_tool_call(tool_name, tool_result=result)
            provenance_meta = {
                "external_content_tainted": bool(is_tainted),
                "provenance_recorded_clean": not bool(is_tainted),
                "taint_sources": list(taint_sources) if is_tainted else [],
            }
        manifest = {
            "manifest_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "task_id": identity.get("task_id"),
            "conversation_id": identity.get("conversation_id"),
            "team_id": identity.get("team_id"),
            "agent_id": identity.get("agent_id"),
            "named_agent_type": identity.get("named_agent_type"),
            "tool_name": tool_name,
            "tool_use_id": tool_use_id,
            **provenance_meta,
            **details,
            "blocks": blocks,
        }
        manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        manifest_path.write_text(manifest_text, encoding="utf-8")
        artifact_id = self._register_offloaded_artifact(
            artifact_root=artifact_root,
            manifest_path=manifest_path,
            manifest_text=manifest_text,
            blocks=blocks,
            identity=identity,
            tool_name=tool_name,
            tool_use_id=tool_use_id,
        )
        return {
            "artifact_id": artifact_id,
            "artifact_dir": str(artifact_root),
            "artifact_manifest_path": str(manifest_path),
            "blocks": blocks,
            "identity": identity,
        }

    def _register_offloaded_artifact(
        self,
        *,
        artifact_root: Path,
        manifest_path: Path,
        manifest_text: str,
        blocks: list[Dict[str, Any]],
        identity: Dict[str, Any],
        tool_name: str,
        tool_use_id: str,
    ) -> Optional[str]:
        repo = self.artifact_repository
        team_id = str(identity.get("team_id") or self.team_id or "").strip()
        if repo is None or not team_id:
            return None
        task_id = str(identity.get("task_id") or "").strip()
        try:
            owner_person_id = ""
            if task_id and self.task_manager is not None:
                getter = getattr(self.task_manager, "get_task_info", None)
                if callable(getter):
                    info = getter(task_id)
                    owner_person_id = str(getattr(info, "owner_person_id", "") or "").strip()
            manifest_bytes = manifest_text.encode("utf-8")
            total_bytes = len(manifest_bytes) + sum(int(b.get("bytes") or 0) for b in blocks)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            row = repo.register_artifact(
                team_id=team_id,
                storage_path=str(manifest_path),
                owner_canonical_user_id=owner_person_id,
                owner_agent_id=str(identity.get("agent_id") or self.agent_id or ""),
                source_task_id=task_id,
                source_conversation_id=str(identity.get("conversation_id") or ""),
                source_tool_name=str(tool_name or ""),
                source_tool_use_id=str(tool_use_id or ""),
                artifact_kind="tool_result",
                sha256=manifest_sha,
                media_type="application/json",
                size_bytes=total_bytes,
                retention_class=RETENTION_TASK,
                metadata={
                    "artifact_dir": str(artifact_root),
                    "block_count": len(blocks),
                },
                initial_refs=((REF_KIND_TASK, task_id),) if task_id else (),
            )
            return row.artifact_id
        except Exception as exc:  # noqa: BLE001 - offload file is written; fail open with warning
            self.logger.warning(
                "Failed to register offloaded tool-result artifact in ArtifactRepository. "
                "event=artifact_register_failed task_id=%s tool_name=%s path=%s error=%s",
                task_id,
                tool_name,
                manifest_path,
                exc,
            )
            return None

    def _write_blocks(self, artifact_root: Path, result: Any) -> list[Dict[str, Any]]:
        content = result.get("content") if isinstance(result, dict) else None
        source_blocks = content if isinstance(content, list) and content else [{"json": result}]
        blocks: list[Dict[str, Any]] = []
        for index, block in enumerate(source_blocks):
            content_bytes, content_type, suffix, chars = self._block_payload(block)
            path = artifact_root / f"block_{index}{suffix}"
            path.write_bytes(content_bytes)
            blocks.append(
                {
                    "index": index,
                    "content_type": content_type,
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "chars": chars,
                    "sha256": hashlib.sha256(content_bytes).hexdigest(),
                }
            )
        return blocks

    @staticmethod
    def _block_payload(block: Any) -> tuple[bytes, str, str, int]:
        if isinstance(block, dict) and "text" in block:
            text = str(block.get("text") or "")
            data = text.encode("utf-8", errors="replace")
            return data, "text/plain", ".txt", len(text)
        if isinstance(block, dict) and "json" in block:
            text = json.dumps(block.get("json"), indent=2, sort_keys=True, ensure_ascii=False, default=str)
            data = (text + "\n").encode("utf-8", errors="replace")
            return data, "application/json", ".json", len(text)
        if isinstance(block, dict) and "image" in block:
            image = block.get("image") if isinstance(block.get("image"), dict) else {}
            image_format = str(image.get("format") or "unknown").lower()
            data = _bytes_from_source(image.get("source"))
            return data, f"image/{image_format}", f".{_safe_slug(image_format, fallback='bin')}", 0
        if isinstance(block, dict) and "document" in block:
            document = block.get("document") if isinstance(block.get("document"), dict) else {}
            document_format = str(document.get("format") or "unknown").lower()
            data = _bytes_from_source(document.get("source"))
            return data, f"application/{document_format}", f".{_safe_slug(document_format, fallback='bin')}", 0
        text = _safe_json_dumps(block)
        data = (text + "\n").encode("utf-8", errors="replace")
        return data, "application/json", ".json", len(text)

    def _identity(self, event: AfterToolCallEvent) -> Dict[str, Any]:
        return self.identity_for(getattr(event, "agent", None))

    def identity_for(self, agent: Any) -> Dict[str, Any]:
        """Who a saved result belongs to: the agent, its team and its current task."""

        task_manager = getattr(agent, "task_manager", None) or self.task_manager
        task_id = TURN_CONTEXT_PORT.require().bound_task_id()
        task_info = None
        if task_manager is not None and task_id:
            try:
                task_info = task_manager.get_task_info(task_id)
            except Exception:
                task_info = None
        task_meta = getattr(task_info, "meta", None)
        return {
            "task_id": task_id,
            "conversation_id": getattr(task_meta, "conversation_id", None),
            "team_id": getattr(agent, "team_id", None) or self.team_id,
            "agent_id": getattr(agent, "id", None) or self.agent_id,
            "named_agent_type": getattr(agent, "named_agent_type", None) or self.named_agent_type,
        }

    @staticmethod
    def _value_from_result(result: Any, key: str) -> Any:
        return result.get(key) if isinstance(result, dict) else None


class TaskAwareToolResultOffloader:
    """Replace oversized tool results with bounded previews and artifact references."""

    _EVENTS_KEY = "tool_result_budget_events"
    _MAX_TRACKED_OFFLOAD_SIGNATURES = 4096

    def __init__(
        self,
        *,
        config: Optional[ToolResultOffloaderConfig] = None,
        max_tokens_per_call: Optional[int] = None,
        inner_loop_context: Optional[Mapping[str, Any]] = None,
        model: Any = None,
        artifact_root: Union[str, Path],
        task_manager: Any = None,
        team_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        named_agent_type: Optional[str] = None,
        artifact_repository: Optional[ArtifactRepository] = None,
        logger_: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config or ToolResultOffloaderConfig(max_tokens_per_call=max_tokens_per_call)
        if max_tokens_per_call is not None:
            self.config.max_tokens_per_call = max_tokens_per_call
        if isinstance(inner_loop_context, Mapping):
            self._apply_inner_loop_hygiene_config(inner_loop_context)
        self.model = model
        self.task_manager = task_manager
        self.logger = logger_ or logger
        # Bounded per-offloader provenance set of (tool_use_id, sha256(block_text))
        # for replacements produced by this offloader. No production caller repeats
        # _after_tool_call on an already-replaced result today; this guards against
        # repeated hook calls on genuine offloader outputs without trusting raw JSON
        # keys in untrusted tool output.
        self._produced_replacements_lock = threading.Lock()
        self._produced_replacements: OrderedDict[tuple[str, str], None] = OrderedDict()
        self.storage = TaskAwareWorkspaceStorage(
            artifact_root=artifact_root,
            task_manager=task_manager,
            team_id=team_id,
            agent_id=agent_id,
            named_agent_type=named_agent_type,
            artifact_repository=artifact_repository,
            logger_=self.logger,
        )

    def _apply_inner_loop_hygiene_config(self, inner_loop_context: Mapping[str, Any]) -> None:
        if "enabled" in inner_loop_context:
            self.config.hygiene_enabled = bool(inner_loop_context.get("enabled", True))
        raw_filters = inner_loop_context.get("filters")
        if isinstance(raw_filters, Mapping):
            self.config.filters = {
                str(name): dict(value)
                for name, value in raw_filters.items()
                if isinstance(value, Mapping)
            }
        head_tokens = positive_int(inner_loop_context.get("preserve_head_tokens"))
        if head_tokens is not None:
            self.config.preserve_head_tokens = head_tokens
        tail_tokens = positive_int(inner_loop_context.get("preserve_tail_tokens"))
        if tail_tokens is not None:
            self.config.preserve_tail_tokens = tail_tokens

    def register_hooks(self, registry: HookRegistry) -> None:
        registry.add_callback(AfterToolCallEvent, self._after_tool_call)

    def _after_tool_call(self, event: AfterToolCallEvent) -> None:
        if not self.config.enabled:
            return
        if TOOL_CALL_SCOPE_PORT.require().in_tool_script():
            # The result goes to the tool script, not the model; the script's
            # own result is offloaded like any other (custom_tools.tool_script_context).
            return
        if _is_structured_output_tool(event):
            return
        tool_use_id = event.tool_use.get("toolUseId") or self._result_value(event.result, "toolUseId")
        tool_use_id_key = str(tool_use_id or "")
        if self._is_already_offloaded(event.result, tool_use_id=tool_use_id_key):
            return

        per_call_limit = _resolved_positive_int(self.config.max_tokens_per_call)
        tool_name = _tool_name(event)
        original_status = self._result_value(event.result, "status")
        replacement_status = self._normalized_replacement_status(
            original_status,
            tool_name=tool_name,
            tool_use_id=tool_use_id,
        )

        # Ingestion-time hygiene runs independently of max_tokens_per_call so
        # noisy payloads are offloaded once before the model sees them and
        # already-sent tool results stay byte-stable across inner-loop calls.
        replaced_indices = self._apply_ingestion_hygiene(
            event,
            tool_name=tool_name,
            tool_use_id=tool_use_id,
            original_status=original_status,
            replacement_status=replacement_status,
            per_call_limit=per_call_limit,
        )

        if per_call_limit is None:
            return
        content = event.result.get("content") if isinstance(event.result, dict) else None
        if isinstance(content, list) and content and len(replaced_indices) == len(content):
            return

        # A failed result may hold only text: Anthropic refuses one with a
        # picture, and it would stay in the conversation for every later call.
        media = [
            block
            for block in (content if isinstance(content, list) and replacement_status != "error" else [])
            if _is_media_block(block)
        ]
        result_text = _safe_json_dumps(event.result)
        result_tokens = self._estimate_tool_result_tokens(event)
        if result_tokens <= per_call_limit:
            return

        event_details = {
            "offload_kind": "per_call_limit",
            "reason": "per_call_limit_exceeded",
            "tool_name": tool_name,
            "tool_use_id": tool_use_id,
            "result_tokens": result_tokens,
            "result_chars": len(result_text),
            "max_tool_result_tokens_per_call": per_call_limit,
            "original_status": original_status,
            "original_result_preview": _compact_preview(event.result, max_chars=1200),
        }
        request_state = event.invocation_state.setdefault("request_state", {})
        try:
            stored = self.storage.store_result(
                result=event.result,
                event=event,
                tool_name=tool_name,
                result_tokens=result_tokens,
                result_text=result_text,
                max_tokens_per_call=per_call_limit,
                preview_tokens=self.config.preview_tokens,
                replacement_status=replacement_status,
            )
        except Exception as exc:
            self.logger.warning(
                "An oversized tool result could not be saved, so the model gets only its start and end. "
                "event=tool_result_save_failed tool=%s toolUseId=%s result_tokens=%s max_tokens=%s "
                "error_type=%s error=%s",
                tool_name,
                tool_use_id,
                result_tokens,
                per_call_limit,
                type(exc).__name__,
                exc,
            )
            request_state.setdefault(self._EVENTS_KEY, []).append(
                {**event_details, "saved": False, "error_type": type(exc).__name__}
            )
            # Blocks the hygiene step saved before this still point to their files.
            blocks = content if isinstance(content, list) else []
            saved = [block for index, block in enumerate(blocks) if index in replaced_indices]
            if saved:
                event.result = {**event.result, "content": [block for block in blocks if block not in saved]}
            payload = self._unsaved_payload(
                event=event,
                tool_name=tool_name,
                result_tokens=result_tokens,
                result_text=result_text,
                per_call_limit=per_call_limit,
            )
            if saved and not self._fits_with(payload, saved, per_call_limit, event=event):
                payload["saved_parts"] = self._saved_part_paths(payload, saved, per_call_limit, event=event)
                payload["mitigation_hints"].append(f"saved_parts lists parts that were saved. {READ_SAVED_RESULT_HINT}")
                saved = []
            self._replace_result(event, tool_use_id, replacement_status, payload, [*saved, *media])
            return

        payload = self._replacement_payload(
            event=event,
            tool_name=tool_name,
            result_tokens=result_tokens,
            result_text=result_text,
            per_call_limit=per_call_limit,
            stored=stored,
        )
        request_state.setdefault(self._EVENTS_KEY, []).append({
            **event_details,
            "original_status": stored.get("original_status"),
            "artifact_path": stored.get("artifact_manifest_path"),
            "artifact_manifest_path": stored.get("artifact_manifest_path"),
            "artifact_dir": stored.get("artifact_dir"),
        })
        self.logger.warning(
            "Tool result offloaded: tool=%s toolUseId=%s result_tokens=%s max_tokens=%s manifest=%s",
            tool_name,
            tool_use_id,
            result_tokens,
            per_call_limit,
            stored.get("artifact_manifest_path"),
        )

        self._replace_result(event, tool_use_id, replacement_status, payload, media)

    def _tokens_as_sent(self, event: AfterToolCallEvent, payload: Dict[str, Any]) -> int:
        model = getattr(getattr(event, "agent", None), "model", None) or self.model
        return count_text_tokens(model, _json_as_sent(payload))

    def _fits_with(
        self, payload: Dict[str, Any], blocks: Sequence[Any], limit: int, *, event: AfterToolCallEvent
    ) -> bool:
        """Whether ``payload`` and the already saved ``blocks`` together stay within the per-call limit."""

        model = getattr(getattr(event, "agent", None), "model", None) or self.model
        kept = sum(count_text_tokens(model, str(block.get("text") or "")) for block in blocks)
        return self._tokens_as_sent(event, payload) + kept <= limit

    def _saved_part_paths(
        self, payload: Dict[str, Any], blocks: Sequence[Any], limit: int, *, event: AfterToolCallEvent
    ) -> list[str]:
        """Where the saved ``blocks`` can be read, in place of the blocks; as many as fit, then how many more."""

        manifests = [json.loads(block["text"]).get("artifact_manifest_path") for block in blocks]
        paths = [str(manifest) for manifest in manifests if manifest]
        # Room for the hint and for the note of what does not fit.
        budget = limit - _SAVED_PARTS_NOTE_TOKENS
        fitting = len(paths)
        while fitting and self._tokens_as_sent(event, {**payload, "saved_parts": paths[:fitting]}) > budget:
            fitting //= 2
        if fitting == len(paths):
            return paths
        self.logger.warning(
            "Some saved parts of a tool result are not listed for the model, because the list is too long. "
            "event=tool_result_saved_parts_left_out tool=%s toolUseId=%s listed=%s saved=%s",
            payload.get("tool_name"),
            payload.get("tool_use_id"),
            fitting,
            len(paths),
        )
        return [*paths[:fitting], f"{len(paths) - fitting} more saved parts are not listed"]

    def _replace_result(
        self,
        event: AfterToolCallEvent,
        tool_use_id: Any,
        status: Literal["success", "error"],
        payload: Dict[str, Any],
        kept_blocks: Sequence[Any],
    ) -> None:
        """Give the model ``payload`` as the result's text, followed by the blocks kept as they were."""

        serialized_replacement = _json_as_sent(payload)
        self._record_produced_replacement(str(tool_use_id or ""), serialized_replacement)
        event.result = {
            "toolUseId": tool_use_id,
            "status": status,
            "content": [{"text": serialized_replacement}, *kept_blocks],
        }

    def _apply_ingestion_hygiene(
        self,
        event: AfterToolCallEvent,
        *,
        tool_name: str,
        tool_use_id: Any,
        original_status: Any,
        replacement_status: Literal["success", "error"],
        per_call_limit: Optional[int],
    ) -> set[int]:
        if not self.config.hygiene_enabled or not self.config.offload_text_blocks:
            return set()
        if tool_name in self.config.hygiene_exempt_tools:
            return set()
        if not isinstance(event.result, dict):
            return set()
        content = event.result.get("content")
        if not isinstance(content, list) or not content:
            return set()

        model = getattr(getattr(event, "agent", None), "model", None) or self.model

        def estimate(value: str) -> int:
            return count_text_tokens(model, value)
        tool_use_id_key = str(tool_use_id or "")
        new_content = list(content)
        replaced_indices: set[int] = set()
        for index, block in enumerate(content):
            if not isinstance(block, dict) or not isinstance(block.get("text"), str):
                continue
            text = block["text"]
            if not text:
                continue
            if self._is_produced_replacement_block(block, tool_use_id=tool_use_id_key):
                replaced_indices.add(index)
                continue
            block_tokens = estimate(text)
            decision = classify_tool_result_text(
                text,
                filters=self.config.filters,
                estimate_tokens=estimate,
                text_tokens=block_tokens,
                max_tokens_per_call=per_call_limit,
            )
            if decision is None:
                continue
            block_result = {"content": [{"text": text}]}
            identity = self.storage.identity_for(getattr(event, "agent", None))
            tool_use_id_str = str(tool_use_id or "tool")
            planned_dir, planned_manifest = self.storage.plan_artifact_location(
                result=block_result,
                identity=identity,
                tool_name=tool_name,
                tool_use_id=tool_use_id_str,
            )
            max_payload_tokens = int(block_tokens * self.config.max_hygiene_payload_ratio)
            payload = build_hygiene_replacement_payload(
                filter_name=decision.filter_name,
                reason=decision.reason,
                text=text,
                artifact_path=str(planned_manifest),
                estimate_tokens=estimate,
                preserve_head_tokens=self.config.preserve_head_tokens,
                preserve_tail_tokens=self.config.preserve_tail_tokens,
                artifact_only=False,
                original_chars=len(text),
                original_tokens=block_tokens,
                include_offloaded_flag=True,
                tool_name=tool_name,
                tool_use_id=str(tool_use_id) if tool_use_id is not None else None,
                artifact_dir=str(planned_dir),
                max_payload_tokens=max_payload_tokens,
            )
            serialized_payload = serialize_hygiene_replacement_payload(payload)
            payload_tokens = estimate(serialized_payload)
            if payload_tokens > max_payload_tokens:
                self.logger.debug(
                    "Skipping ingestion hygiene offload because replacement is not meaningfully smaller: "
                    "event=tool_result_hygiene_offload_skipped tool=%s toolUseId=%s filter=%s "
                    "original_tokens=%s payload_tokens=%s max_payload_tokens=%s",
                    tool_name,
                    tool_use_id,
                    decision.filter_name,
                    block_tokens,
                    payload_tokens,
                    max_payload_tokens,
                )
                continue
            try:
                stored = self.storage.write_artifact(
                    result=block_result,
                    identity=identity,
                    tool_name=tool_name,
                    tool_use_id=tool_use_id_str,
                    reason=decision.filter_name,
                    details={
                        "offload_kind": "ingestion_hygiene",
                        "filter": decision.filter_name,
                        "original_status": original_status,
                        "replacement_status": replacement_status,
                        "original_chars": len(text),
                        "original_tokens": block_tokens,
                    },
                    artifact_root_override=planned_dir,
                )
            except Exception as exc:
                self.logger.warning(
                    "Failed to offload noisy tool result at ingestion: tool=%s toolUseId=%s filter=%s error=%s",
                    tool_name,
                    tool_use_id,
                    decision.filter_name,
                    exc,
                )
                continue

            self._record_produced_replacement(tool_use_id_key, serialized_payload)
            new_content[index] = {"text": serialized_payload}
            replaced_indices.add(index)
            request_state = event.invocation_state.setdefault("request_state", {})
            request_state.setdefault(self._EVENTS_KEY, []).append(
                {
                    "offload_kind": "ingestion_hygiene",
                    "filter": decision.filter_name,
                    "reason": decision.reason,
                    "tool_name": tool_name,
                    "tool_use_id": tool_use_id,
                    "result_tokens": block_tokens,
                    "result_chars": len(text),
                    "retained_tokens": payload.get("retained_tokens"),
                    "original_status": original_status,
                    "artifact_path": stored.get("artifact_manifest_path"),
                    "artifact_manifest_path": stored.get("artifact_manifest_path"),
                    "artifact_dir": stored.get("artifact_dir"),
                }
            )
            self.logger.warning(
                "Tool result hygiene offloaded at ingestion: event=tool_result_hygiene_offloaded "
                "tool=%s toolUseId=%s filter=%s original_tokens=%s retained_tokens=%s manifest=%s",
                tool_name,
                tool_use_id,
                decision.filter_name,
                block_tokens,
                payload.get("retained_tokens"),
                stored.get("artifact_manifest_path"),
            )

        if replaced_indices and new_content != content:
            event.result = {
                "toolUseId": tool_use_id,
                "status": replacement_status,
                "content": new_content,
            }
        return replaced_indices

    def _normalized_replacement_status(
        self,
        original_status: object,
        *,
        tool_name: str,
        tool_use_id: object,
    ) -> Literal["success", "error"]:
        if not self.config.preserve_original_status:
            return "success"
        if original_status == "error":
            return "error"
        if original_status in {None, "", "success"}:
            return "success"
        self.logger.warning(
            "Oversized tool result had an invalid status; replacement will fail closed. "
            "event=tool_result_invalid_status tool=%s toolUseId=%s original_status=%r",
            tool_name,
            tool_use_id,
            original_status,
        )
        return "error"

    def _estimate_tool_result_tokens(self, event: AfterToolCallEvent) -> int:
        model = getattr(getattr(event, "agent", None), "model", None) or self.model
        return count_message_tokens(model, [{"role": "user", "content": [{"toolResult": event.result}]}])

    def _preview(self, event: AfterToolCallEvent, max_tokens: int) -> str:
        """The result's start and end within ``max_tokens``, counted quoted as JSON, as the model gets it."""

        model = getattr(getattr(event, "agent", None), "model", None) or self.model
        return _start_and_end(
            self._preview_source(event.result),
            max_tokens=max(0, max_tokens),
            estimate=lambda text: count_text_tokens(model, _json_as_sent(text)),
        )

    def _unsaved_payload(
        self,
        *,
        event: AfterToolCallEvent,
        tool_name: str,
        result_tokens: int,
        result_text: str,
        per_call_limit: int,
    ) -> Dict[str, Any]:
        """What the model reads when saving failed: a preview, and that the rest is lost."""

        preview_tokens = int(per_call_limit * UNSAVED_PREVIEW_SHARE)
        return {
            "status": UNSAVED_RESULT_STATUS,
            "message": (
                "This tool result was larger than the per-call limit and could not be saved. "
                "Only the preview and any blocks after it are left; the rest cannot be read back."
            ),
            "tool_name": tool_name,
            "tool_use_id": event.tool_use.get("toolUseId") or self._result_value(event.result, "toolUseId"),
            "original_tokens": result_tokens,
            "original_chars": len(result_text),
            "max_tool_result_tokens_per_call": per_call_limit,
            "preview_tokens": preview_tokens,
            "preview": self._preview(event, preview_tokens),
            "mitigation_hints": [
                "If the missing part matters, get it with narrower parameters. Do not repeat a call that changes something.",
            ],
        }

    def _replacement_payload(
        self,
        *,
        event: AfterToolCallEvent,
        tool_name: str,
        result_tokens: int,
        result_text: str,
        per_call_limit: int,
        stored: Dict[str, Any],
    ) -> Dict[str, Any]:
        identity = stored.get("identity") if isinstance(stored.get("identity"), dict) else {}
        payload: Dict[str, Any] = {
            "offloaded_tool_result": True,
            "status": "offloaded",
            "message": f"This tool result was larger than the per-call limit. {SAVED_RESULT_MESSAGE}",
            "tool_name": tool_name,
            "tool_use_id": event.tool_use.get("toolUseId") or self._result_value(event.result, "toolUseId"),
            "task_id": identity.get("task_id"),
            "conversation_id": identity.get("conversation_id"),
            "artifact_manifest_path": stored.get("artifact_manifest_path"),
            "artifact_dir": stored.get("artifact_dir"),
            "original_tokens": result_tokens,
            "original_chars": len(result_text),
            "max_tool_result_tokens_per_call": per_call_limit,
            "preview_tokens": self.config.preview_tokens,
            "preview": self._preview(event, int(self.config.preview_tokens)),
            "blocks": [
                {
                    "index": block.get("index"),
                    "content_type": block.get("content_type"),
                    "path": block.get("path"),
                    "bytes": block.get("bytes"),
                }
                for block in stored.get("blocks", [])
                if isinstance(block, dict)
            ],
            "mitigation_hints": [
                "Read bounded excerpts with inspect_tool_result_artifact (use action='read_json' with json_path for JSON fields, or action='read_chars' with start_char for long lines).",
                "Rerun the prior tool with narrower parameters when possible.",
            ],
        }
        outline_info = self._result_json_outline(event.result)
        if outline_info is not None:
            block_index, outline, outline_truncated = outline_info
            payload["json_outline"] = outline
            payload["json_outline_truncated"] = outline_truncated
            if block_index != 0:
                payload["json_outline_block_index"] = block_index
        return payload

    @staticmethod
    def _result_json_outline(result: Any) -> Optional[tuple[int, Dict[str, str], bool]]:
        if not isinstance(result, dict) or not isinstance(result.get("content"), list):
            return None
        for index, block in enumerate(result["content"]):
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("text"), str):
                summarized = summarize_json_text(block["text"], max_chars_budget=2600)
                if summarized is not None:
                    return index, summarized[0], summarized[1]
            elif "json" in block and isinstance(block.get("json"), (dict, list)):
                outline, truncated = build_json_outline(block["json"], max_chars_budget=2600)
                if outline:
                    return index, outline, truncated
        return None

    @staticmethod
    def _preview_source(result: Any) -> str:
        if isinstance(result, dict) and isinstance(result.get("content"), list):
            parts: list[str] = []
            for block in result["content"]:
                if isinstance(block, dict) and "text" in block:
                    parts.append(str(block.get("text") or ""))
                elif isinstance(block, dict) and "json" in block:
                    parts.append(json.dumps(block.get("json"), indent=2, sort_keys=True, ensure_ascii=False, default=str))
            if parts:
                return "\n".join(parts)
            # Never the bytes of a picture or document as text.
            other = [block for block in result["content"] if not _is_media_block(block)]
            return _safe_json_dumps({**result, "content": other}) if other else ""
        return _safe_json_dumps(result)

    def _record_produced_replacement(self, tool_use_id: str, serialized_text: str) -> None:
        digest = hashlib.sha256(
            serialized_text.encode("utf-8", errors="surrogatepass")
        ).hexdigest()
        key = (tool_use_id, digest)
        with self._produced_replacements_lock:
            self._produced_replacements[key] = None
            self._produced_replacements.move_to_end(key)
            while len(self._produced_replacements) > self._MAX_TRACKED_OFFLOAD_SIGNATURES:
                self._produced_replacements.popitem(last=False)

    def _is_produced_replacement_block(self, block: Any, *, tool_use_id: str) -> bool:
        if not isinstance(block, dict) or not isinstance(block.get("text"), str):
            return False
        digest = hashlib.sha256(
            block["text"].encode("utf-8", errors="surrogatepass")
        ).hexdigest()
        with self._produced_replacements_lock:
            return (tool_use_id, digest) in self._produced_replacements

    def _is_already_offloaded(self, result: Any, *, tool_use_id: str) -> bool:
        if not isinstance(result, dict):
            return False
        content = result.get("content")
        if not isinstance(content, list) or not content:
            return False
        return all(
            self._is_produced_replacement_block(block, tool_use_id=tool_use_id)
            for block in content
        )

    @staticmethod
    def _result_value(result: Any, key: str) -> Any:
        return result.get(key) if isinstance(result, dict) else None


def _is_media_block(block: Any) -> bool:
    return isinstance(block, dict) and any(key in block for key in _MEDIA_BLOCK_KEYS)


def _json_as_sent(value: Any) -> str:
    """JSON for the model with readable non-English text; ASCII escapes would multiply its tokens.

    A lone surrogate, which no provider request can carry, stays an escape.
    """

    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)
    return text.encode("utf-8", errors="backslashreplace").decode("utf-8")


def _start_and_end(text: str, *, max_tokens: int, estimate: Callable[[str], int]) -> str:
    """``text`` within ``max_tokens``: whole, or its start and end around a note of what is missing."""

    if estimate(text) <= max_tokens:
        return text

    def note(characters: int) -> str:
        return f"\n[... {characters} characters left out ...]\n"

    budget = max_tokens - estimate(note(len(text)))
    tail_tokens = int(budget * PREVIEW_TAIL_SHARE)
    if tail_tokens <= 0:
        # Too small a budget for both ends and the note.
        return truncate_to_token_budget(text, max_tokens=max_tokens, estimate=estimate)
    head = truncate_to_token_budget(text, max_tokens=budget - tail_tokens, estimate=estimate)
    tail = truncate_to_token_budget(text[len(head):], max_tokens=tail_tokens, estimate=estimate, from_tail=True)
    return f"{head}{note(len(text) - len(head) - len(tail))}{tail}"


def _is_structured_output_tool(event: AfterToolCallEvent) -> bool:
    selected_tool = event.selected_tool
    if getattr(selected_tool, "tool_type", None) == "structured_output":
        return True
    if getattr(selected_tool, "tool_name", None) in STRUCTURED_OUTPUT_TOOL_NAMES:
        return True
    return event.tool_use.get("name") in STRUCTURED_OUTPUT_TOOL_NAMES


def _tool_name(event: AfterToolCallEvent) -> str:
    unwrapped = unwrap_tool_use(event.tool_use)
    if unwrapped.name:
        return unwrapped.name
    return str(event.tool_use.get("name") or getattr(event.selected_tool, "tool_name", None) or "unknown")


def _resolved_positive_int(raw_value: Optional[int]) -> Optional[int]:
    if raw_value is None:
        return None
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _safe_slug(value: str, *, fallback: str = "unknown") -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(value or "").strip()).strip("-._")
    return (slug or fallback)[:80]


def _safe_json_dumps(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)


def _compact_preview(value: Any, *, max_chars: int) -> str:
    text = _safe_json_dumps(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"...<truncated {len(text) - max_chars} chars>"


def _bytes_from_source(source: Any) -> bytes:
    if isinstance(source, dict):
        data = source.get("bytes")
    else:
        data = source
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    if data is None:
        return b""
    return str(data).encode("utf-8", errors="replace")
