"""Filtered inner-loop context management for Strands tool transcripts."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

from strands.agent.conversation_manager.conversation_manager import ConversationManager
from strands.hooks import AfterModelCallEvent, BeforeInvocationEvent, BeforeModelCallEvent, HookRegistry
from strands.types.exceptions import ContextWindowOverflowException

from custom_agents.context_images import ImageReplacementSummary, replace_old_context_images
from custom_agents.context_recovery import (
    claim_context_recovery_attempt,
    invocation_request_state,
    max_total_recovery_attempts,
    min_reduction_tokens,
)
from custom_agents.token_estimation import count_message_tokens, count_text_tokens
from custom_agents.tool_result_hygiene import (
    DEFAULT_FILTER_CONFIG,
    DEFAULT_PRESERVE_HEAD_TOKENS,
    DEFAULT_PRESERVE_TAIL_TOKENS,
    build_hygiene_replacement_payload,
    parse_managed_replacement,
    positive_int,
)
from ua_kernel.ports.agent_tools_runtime import WorkspaceArtifactStorageHandle
from access_catalog.tool_use_unwrap import unwrap_tool_use

logger = logging.getLogger(__name__)


DEFAULT_INNER_LOOP_CONTEXT_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "max_total_tokens": 225000,
    "warning_ratio": 0.75,
    "aggressive_ratio": 0.90,
    "preserve_recent_messages": 8,
    "preserve_head_tokens": 300,
    "preserve_tail_tokens": 200,
    "max_images_per_request": 4,
    "projected_token_pressure": {
        "enabled": True,
        "threshold_ratio": 0.85,
        "target_ratio": 0.75,
        "fallback_context_window_tokens": None,
    },
    "coding_clarity_clearing": {
        "enabled": True,
        "frontier_trigger_tokens": 56000,
        "frontier_target_tokens": 32000,
        "small_window_cutoff_tokens": 64000,
        "small_trigger_tokens": 30000,
        "small_target_tokens": 18000,
        "min_batch_reduction_tokens": 2000,
    },
    "reactive_overflow": {
        "max_total_recovery_attempts": 3,
        "min_reduction_tokens": 1,
    },
    "filters": DEFAULT_FILTER_CONFIG,
}


def merge_inner_loop_context_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge user inner-loop context config over runtime defaults."""

    def merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(base)
        for key, value in (override or {}).items():
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = merge(result[key], value)
            else:
                result[key] = value
        return result

    return merge(DEFAULT_INNER_LOOP_CONTEXT_CONFIG, dict(config or {}))


@dataclass
class _ToolTextBlock:
    message_index: int
    content_index: int
    item_index: int
    tool_use_id: str
    text: str


class FilteredToolResultConversationManager(ConversationManager):
    """Manage inner-loop tool transcript pressure while keeping normal prefixes byte-stable.

    Noisy or oversized tool results are offloaded once at ingestion in
    ``TaskAwareToolResultOffloader`` before the model sees them. Below
    overflow and projected-pressure thresholds this manager leaves already-seen
    tool results untouched so prompt-cache prefixes do not diverge mid-turn.
    """

    _WARNING_KEY = "filtered_tool_result_context_warning_level"
    _PROJECTED_PRESSURE_WARNING_KEY = "filtered_tool_result_projected_pressure_warning"
    _PROJECTED_ACCOUNTING_KEY = "filtered_tool_result_projected_accounting"
    _ESTIMATED_ARTIFACT_REPLACEMENT_TOKENS = 180

    def __init__(
        self,
        *,
        config: Optional[Dict[str, Any]] = None,
        storage: WorkspaceArtifactStorageHandle,
        logger_: Optional[logging.Logger] = None,
        model: Any = None,
        workload_profile: str = "chat",
    ) -> None:
        super().__init__()
        self.config = merge_inner_loop_context_config(config)
        # Offloaded results are runtime records in state/tool_results, which
        # agent tools cannot open directly; inspect_tool_result_artifact reads
        # them with an ownership check. The runtime agent hands in the per-call
        # offloader's storage, which knows the agent, team and task: Strands
        # passes its own Agent to hooks, and that object knows none of them.
        self.storage = storage
        self.logger = logger_ or logger
        self.model = model
        self.workload_profile = str(workload_profile or "chat").strip().lower() or "chat"
        self._seen_tool_result_ids: set[str] = set()
        self._pending_tool_result_ids: set[str] = set()
        self._pending_model_call_event: BeforeModelCallEvent | None = None
        self._pending_replaced_image_tokens_freed: int = 0
        self._projected_pressure_missing_limit_warned = False
        self._coding_clarity_next_trigger_tokens: Optional[int] = None
        self._active_invocation_state: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
            f"filtered_tool_result_context_invocation_state_{id(self)}",
            default=None,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("enabled", True))

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        super().register_hooks(registry, **kwargs)
        registry.add_callback(BeforeInvocationEvent, self._on_before_invocation)
        registry.add_callback(BeforeModelCallEvent, self._on_before_model_call)
        registry.add_callback(AfterModelCallEvent, self._on_after_model_call)

    def apply_management(self, agent: Any, **kwargs: Any) -> None:
        self._manage_messages(agent, invocation_state=kwargs.get("invocation_state") or {})

    def reduce_context(self, agent: Any, e: Exception | None = None, **kwargs: Any) -> None:
        invocation_state = kwargs.get("invocation_state") or self._active_invocation_state.get() or {}
        attempt = claim_context_recovery_attempt(
            invocation_request_state(invocation_state),
            max_attempts=max_total_recovery_attempts(self.config),
            phase="inner_reduce",
        )
        if not attempt.allowed:
            self._raise_context_overflow(
                e,
                "Context recovery attempt budget was exhausted before the active transcript could be reduced.",
            )

        messages = getattr(agent, "messages", None)
        if not self.enabled or not isinstance(messages, list) or not messages:
            self._raise_context_overflow(e, "Active transcript has no reducible messages.")

        tokens_before = self._message_token_count(messages, agent=agent)
        fingerprint_before = self._message_fingerprint(messages)
        changed_blocks = self._manage_messages(
            agent,
            invocation_state=invocation_state,
            force_aggressive=True,
            reduce_current_tool_results=True,
            emit_pressure_warnings=False,
        )
        if changed_blocks > 0:
            self._coding_clarity_next_trigger_tokens = None
        def _measure_after() -> tuple[int, int, int, int, bool, bool]:
            t_after = self._message_token_count(messages, agent=agent)
            p_before, p_after, overhead = self._projected_totals(
                invocation_state, message_tokens_before=tokens_before, message_tokens_after=t_after
            )
            chg = fingerprint_before != self._message_fingerprint(messages)
            return t_after, p_before, p_after, overhead, chg, chg and (tokens_before - t_after) >= min_reduction_tokens(self.config)

        tokens_after, projected_before, projected_after, fixed_overhead, changed, made_progress = _measure_after()
        task_id = self.storage.identity_for(agent).get("task_id")
        context_window_limit = self._positive_int(getattr(getattr(agent, "model", None), "context_window_limit", None))
        overflow_need = (
            projected_after - context_window_limit + 1
            if context_window_limit is not None and projected_after >= context_window_limit
            else (0 if made_progress else min_reduction_tokens(self.config))
        )
        if overflow_need > 0 and (
            extra_images := self._maybe_replace_old_images(
                agent, force_to_limit=True, overflow_free_tokens=overflow_need
            ).replaced_count
        ) > 0:
            changed_blocks += extra_images
            self._coding_clarity_next_trigger_tokens = None
            tokens_after, projected_before, projected_after, fixed_overhead, changed, made_progress = _measure_after()
        retry_can_help = context_window_limit is None or fixed_overhead < context_window_limit

        self.logger.warning(
            "event=inner_context_overflow_reduction task_id=%s attempt=%s max_attempts=%s "
            "changed_blocks=%s changed=%s message_tokens_before=%s message_tokens_after=%s "
            "projected_tokens_before=%s projected_tokens_after=%s fixed_overhead_tokens=%s "
            "context_window_limit=%s action=%s",
            task_id,
            attempt.attempt,
            attempt.max_attempts,
            changed_blocks,
            changed,
            tokens_before,
            tokens_after,
            projected_before,
            projected_after,
            fixed_overhead,
            context_window_limit,
            "retry" if made_progress and retry_can_help else "raise",
        )
        if not made_progress:
            self._raise_context_overflow(e, "Active transcript reduction made no measurable token progress.")
        if not retry_can_help:
            self._raise_context_overflow(e, "Fixed provider input overhead exhausts the model context window.")

    def _on_before_invocation(self, event: BeforeInvocationEvent) -> None:
        self._seen_tool_result_ids.clear()
        self._pending_tool_result_ids.clear()
        self._pending_model_call_event = None
        self._pending_replaced_image_tokens_freed = 0
        self._coding_clarity_next_trigger_tokens = None
        self._active_invocation_state.set(getattr(event, "invocation_state", {}) or {})

    def _on_before_model_call(self, event: BeforeModelCallEvent) -> None:
        self._active_invocation_state.set(event.invocation_state)
        if not self.enabled:
            return
        replaced = self._maybe_replace_old_images(event.agent, force_to_limit=False)
        messages = getattr(event.agent, "messages", None)
        has_baseline = self._has_assistant_usage_baseline(messages)
        if not has_baseline:
            # Cold start: Strands recounts current messages per attempt, so subtract only this attempt's replacement.
            self._pending_replaced_image_tokens_freed = 0
        freed = self._pending_replaced_image_tokens_freed if has_baseline else max(0, replaced.estimated_tokens_freed)
        raw_projected = self._positive_int(getattr(event, "projected_input_tokens", None))
        adjusted_projected = raw_projected
        if raw_projected is not None and freed > 0:
            remaining_tokens = self._message_token_count(messages, agent=event.agent) if isinstance(messages, list) else 0
            adjusted_projected = min(raw_projected, max(remaining_tokens, raw_projected - freed))

        self._record_projected_accounting(event, projected_input_tokens=adjusted_projected)
        pressure_metadata = self._projected_pressure_metadata(event, projected_input_tokens=adjusted_projected)
        if pressure_metadata is not None:
            self._manage_messages(
                event.agent,
                invocation_state=event.invocation_state,
                force_aggressive=True,
                forced_target_tokens=pressure_metadata["forced_target_message_tokens"],
                projected_pressure_metadata=pressure_metadata,
            )
        else:
            self._manage_messages(event.agent, invocation_state=event.invocation_state)

        # A request may be rejected, cancelled by a later hook, or retried.
        # Keep the attempted input separate until the model returns successfully.
        self._pending_model_call_event = event
        self._pending_tool_result_ids = {
            block.tool_use_id
            for block in self._collect_tool_text_blocks(event.agent.messages)
            if block.tool_use_id
        }

    def _on_after_model_call(self, event: AfterModelCallEvent) -> None:
        before_event = self._pending_model_call_event
        pending_ids = self._pending_tool_result_ids
        self._pending_model_call_event = None
        self._pending_tool_result_ids = set()
        # Strands calls After hooks in reverse order. The manager registers
        # before retry hooks, so their decision is final when this hook runs.
        if (
            before_event is not None
            and not before_event.cancel
            and event.stop_response is not None
            and event.exception is None
            and not event.retry
        ):
            self._seen_tool_result_ids.update(pending_ids)
            self._pending_replaced_image_tokens_freed = 0

    def _manage_messages(
        self,
        agent: Any,
        *,
        invocation_state: Dict[str, Any],
        force_aggressive: bool = False,
        forced_target_tokens: Optional[int] = None,
        projected_pressure_metadata: Optional[Dict[str, Any]] = None,
        reduce_current_tool_results: bool = False,
        emit_pressure_warnings: bool = True,
    ) -> int:
        messages = getattr(agent, "messages", None)
        if not isinstance(messages, list) or not messages:
            return 0

        replaced_images = 0
        if force_aggressive:
            replaced_images = self._maybe_replace_old_images(agent, force_to_limit=True).replaced_count

        all_blocks = self._collect_tool_text_blocks(messages)
        current_tool_result_ids = {block.tool_use_id for block in all_blocks if block.tool_use_id}
        unseen_tool_result_ids = current_tool_result_ids - self._seen_tool_result_ids

        max_total = self._positive_int(self.config.get("max_total_tokens")) or 225000
        warning_ratio = self._bounded_ratio(self.config.get("warning_ratio"), default=0.75)
        aggressive_ratio = self._bounded_ratio(self.config.get("aggressive_ratio"), default=0.90)
        total_tokens = self._message_token_count(messages, agent=agent)
        self._emit_pressure_notices(
            messages,
            invocation_state=invocation_state,
            emit=emit_pressure_warnings,
            total_tokens=total_tokens,
            max_total=max_total,
            warning_ratio=warning_ratio,
            aggressive_ratio=aggressive_ratio,
            force_aggressive=force_aggressive,
            projected_pressure_metadata=projected_pressure_metadata,
        )
        return replaced_images + self._reduce_for_pressure(
            agent,
            messages,
            total_tokens=total_tokens,
            max_total=max_total,
            warning_ratio=warning_ratio,
            aggressive_ratio=aggressive_ratio,
            force_aggressive=force_aggressive,
            forced_target_tokens=forced_target_tokens,
            reduce_current_tool_results=reduce_current_tool_results,
            unseen_tool_result_ids=unseen_tool_result_ids,
            projected_pressure_metadata=projected_pressure_metadata,
        )

    def _emit_pressure_notices(
        self,
        messages: list[dict[str, Any]],
        *,
        invocation_state: Dict[str, Any],
        emit: bool,
        total_tokens: int,
        max_total: int,
        warning_ratio: float,
        aggressive_ratio: float,
        force_aggressive: bool,
        projected_pressure_metadata: Optional[Dict[str, Any]],
    ) -> None:
        if not emit:
            return
        if total_tokens >= int(max_total * warning_ratio):
            self._append_pressure_warning(
                messages,
                invocation_state=invocation_state,
                level="warning",
                total_tokens=total_tokens,
                max_total=max_total,
                ratio=warning_ratio,
            )
        if projected_pressure_metadata is not None:
            self._append_projected_pressure_warning(
                messages,
                invocation_state=invocation_state,
                metadata=projected_pressure_metadata,
            )
        should_emit_aggressive = force_aggressive or total_tokens >= int(max_total * aggressive_ratio)
        projected_only = projected_pressure_metadata is not None and total_tokens < int(max_total * warning_ratio)
        if should_emit_aggressive and not projected_only:
            self._append_pressure_warning(
                messages,
                invocation_state=invocation_state,
                level="aggressive",
                total_tokens=total_tokens,
                max_total=max_total,
                ratio=aggressive_ratio,
            )

    def _reduce_for_pressure(
        self,
        agent: Any,
        messages: list[dict[str, Any]],
        *,
        total_tokens: int,
        max_total: int,
        warning_ratio: float,
        aggressive_ratio: float,
        force_aggressive: bool,
        forced_target_tokens: Optional[int],
        reduce_current_tool_results: bool,
        unseen_tool_result_ids: set[str],
        projected_pressure_metadata: Optional[Dict[str, Any]],
    ) -> int:
        if not force_aggressive and total_tokens < int(max_total * aggressive_ratio):
            return self._maybe_clear_coding_clarity_batch(
                agent,
                messages,
                total_tokens=total_tokens,
                unseen_tool_result_ids=unseen_tool_result_ids,
            )
        target_tokens = forced_target_tokens if forced_target_tokens is not None else int(max_total * warning_ratio)
        # Only a provider's actual rejection (reduce_context) may shrink results
        # the model has not read yet. Projected pressure is an early signal with
        # headroom left: hiding a result the agent needs for its next step (a
        # staged change id, for example) costs more than the call it might save.
        include_current = reduce_current_tool_results
        reduced_count = self._aggressively_reduce_tool_results(
            agent,
            messages,
            target_tokens=target_tokens,
            skip_tool_result_ids=set() if include_current else unseen_tool_result_ids,
            preserve_recent=not include_current,
            require_seen=not include_current,
        )
        if projected_pressure_metadata is not None:
            if reduced_count > 0:
                self._coding_clarity_next_trigger_tokens = None
            self._log_projected_pressure_reduction(projected_pressure_metadata, reduced_count)
        return reduced_count

    def _coding_clarity_config(self) -> Dict[str, Any]:
        value = self.config.get("coding_clarity_clearing")
        return dict(value) if isinstance(value, dict) else {}

    def _coding_clarity_thresholds(self, agent: Any) -> Optional[tuple[str, int, int, int, Optional[int]]]:
        """Return ``(tier, trigger_tokens, target_tokens, min_batch_reduction, window_limit)`` when active."""
        if self.workload_profile != "coding":
            return None
        cfg = self._coding_clarity_config()
        raw_enabled = cfg.get("enabled", True)
        if isinstance(raw_enabled, bool):
            enabled = raw_enabled
        elif isinstance(raw_enabled, str):
            enabled = raw_enabled.strip().lower() not in {"false", "0", "no", "off", ""}
        else:
            enabled = bool(raw_enabled)
        if not enabled:
            return None

        window_limit = (
            self._positive_int(getattr(getattr(agent, "model", None), "context_window_limit", None))
            or self._positive_int(getattr(self.model, "context_window_limit", None))
            or self._positive_int(self._projected_pressure_config().get("fallback_context_window_tokens"))
        )
        small_cutoff = self._positive_int(cfg.get("small_window_cutoff_tokens")) or 64000
        min_batch = self._positive_int(cfg.get("min_batch_reduction_tokens")) or 2000

        if window_limit is not None and window_limit <= small_cutoff:
            raw_trigger = self._positive_int(cfg.get("small_trigger_tokens")) or 30000
            raw_target = self._positive_int(cfg.get("small_target_tokens")) or 18000
            trigger = min(raw_trigger, max(1, int(window_limit * 0.90)))
            target = min(raw_target, max(1, int(trigger * 0.65)))
            return "small", trigger, target, min_batch, window_limit

        trigger = self._positive_int(cfg.get("frontier_trigger_tokens")) or 56000
        target = min(self._positive_int(cfg.get("frontier_target_tokens")) or 32000, max(1, trigger - 1000))
        return "frontier", trigger, target, min_batch, window_limit

    def _maybe_clear_coding_clarity_batch(
        self,
        agent: Any,
        messages: list[dict[str, Any]],
        *,
        total_tokens: int,
        unseen_tool_result_ids: set[str],
    ) -> int:
        """Clear stale already-seen tool results in coarse hysteresis batches for coding workloads.

        Leaves every unseen tool result untouched and performs zero mutations
        between batches so prompt-cache prefixes remain byte-identical until the
        next coarse ceiling is reached.
        """
        thresholds = self._coding_clarity_thresholds(agent)
        if thresholds is None:
            return 0
        tier, trigger_tokens, target_tokens, min_batch_reduction, window_limit = thresholds
        effective_trigger = (
            max(trigger_tokens, self._coding_clarity_next_trigger_tokens)
            if self._coding_clarity_next_trigger_tokens is not None
            else trigger_tokens
        )
        # Compare coding clarity trigger and target against text only so image
        # estimates never trigger clearing or block it from reaching its target.
        text_tokens = self._message_token_count(self._messages_without_media(messages), agent=agent)
        if text_tokens < effective_trigger:
            return 0
        media_overhead = max(0, total_tokens - text_tokens)

        eligible = self._reducible_tool_blocks(
            messages,
            skip_tool_result_ids=unseen_tool_result_ids,
            preserve_recent=True,
            require_seen=True,
        )
        effective_min_batch = min(min_batch_reduction, max(1, (trigger_tokens - target_tokens) // 4))
        replacement_cost = self._ESTIMATED_ARTIFACT_REPLACEMENT_TOKENS
        reclaimable_estimate = sum(
            savings
            for block in eligible
            if (savings := self.estimate_tokens(block.text) - replacement_cost) >= replacement_cost
        )
        if reclaimable_estimate < effective_min_batch:
            return 0

        try:
            reduced_count = self._aggressively_reduce_tool_results(
                agent,
                messages,
                target_tokens=target_tokens + media_overhead,
                skip_tool_result_ids=unseen_tool_result_ids,
                preserve_recent=True,
                require_seen=True,
                reason="coding clarity batch clearing of stale seen tool results",
            )
        except OSError as exc:
            task_id = self.storage.identity_for(agent).get("task_id")
            self.logger.warning(
                "Skipping optional coding clarity batch clearing due to storage I/O error. "
                "event=coding_clarity_batch_clear_failed workload_profile=coding task_id=%s tier=%s error=%s",
                task_id,
                tier,
                exc,
            )
            return 0
        if reduced_count <= 0:
            return 0

        tokens_after = self._message_token_count(self._messages_without_media(messages), agent=agent)
        hysteresis_band = max(min_batch_reduction, (trigger_tokens - target_tokens) // 2)
        next_trigger = max(trigger_tokens, tokens_after + hysteresis_band)
        self._coding_clarity_next_trigger_tokens = next_trigger
        task_id = self.storage.identity_for(agent).get("task_id")
        self.logger.info(
            "event=coding_clarity_batch_cleared workload_profile=coding task_id=%s tier=%s "
            "tokens_before=%s tokens_after=%s trigger_tokens=%s target_tokens=%s "
            "next_trigger_tokens=%s reduced_tool_results=%s context_window_limit=%s",
            task_id,
            tier,
            text_tokens,
            tokens_after,
            effective_trigger,
            target_tokens,
            next_trigger,
            reduced_count,
            window_limit,
        )
        return reduced_count

    def _log_projected_pressure_reduction(
        self,
        metadata: Dict[str, Any],
        reduced_count: int,
    ) -> None:
        self.logger.warning(
            "strategy=<filtered_tool_result_context.projected_token_pressure> "
            "projected_input_tokens=<%s> context_window_limit=<%s> estimated_utilization=<%s> "
            "threshold_ratio=<%s> target_ratio=<%s> current_message_tokens=<%s> "
            "forced_target_message_tokens=<%s> reduced_tool_results=<%s>",
            metadata.get("projected_input_tokens"),
            metadata.get("context_window_limit"),
            metadata.get("estimated_utilization"),
            metadata.get("threshold_ratio"),
            metadata.get("target_ratio"),
            metadata.get("current_message_tokens"),
            metadata.get("forced_target_message_tokens"),
            reduced_count,
        )

    def _record_projected_accounting(
        self, event: BeforeModelCallEvent, *, projected_input_tokens: Optional[int] = None
    ) -> None:
        resolved = projected_input_tokens if projected_input_tokens is not None else self._positive_int(
            getattr(event, "projected_input_tokens", None)
        )
        messages = getattr(getattr(event, "agent", None), "messages", None)
        if resolved is None or not isinstance(messages, list):
            return
        message_tokens = self._message_token_count(messages, agent=event.agent)
        invocation_request_state(event.invocation_state)[self._PROJECTED_ACCOUNTING_KEY] = {
            "projected_input_tokens": resolved,
            "message_tokens": message_tokens,
            "fixed_overhead_tokens": max(0, resolved - message_tokens),
        }

    def _projected_totals(
        self,
        invocation_state: Dict[str, Any],
        *,
        message_tokens_before: int,
        message_tokens_after: int,
    ) -> tuple[int, int, int]:
        request_state = invocation_request_state(invocation_state)
        accounting = request_state.get(self._PROJECTED_ACCOUNTING_KEY)
        fixed_overhead = 0
        if isinstance(accounting, dict):
            fixed_overhead = max(0, int(accounting.get("fixed_overhead_tokens") or 0))
        return (
            fixed_overhead + message_tokens_before,
            fixed_overhead + message_tokens_after,
            fixed_overhead,
        )

    @staticmethod
    def _message_fingerprint(messages: list[dict[str, Any]]) -> str:
        rendered = json.dumps(messages, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(rendered.encode("utf-8")).hexdigest()

    @staticmethod
    def _raise_context_overflow(error: Exception | None, message: str) -> None:
        if error is not None:
            raise error
        raise ContextWindowOverflowException(message)

    def _reducible_tool_blocks(
        self,
        messages: list[dict[str, Any]],
        *,
        skip_tool_result_ids: set[str],
        preserve_recent: bool = True,
        require_seen: bool = True,
    ) -> list[_ToolTextBlock]:
        preserve_recent_count = self._positive_int(self.config.get("preserve_recent_messages")) or 8
        oldest_allowed_index = max(0, len(messages) - preserve_recent_count) if preserve_recent else len(messages)
        blocks = [
            block
            for block in self._collect_tool_text_blocks(messages)
            if block.message_index < oldest_allowed_index
            and (not require_seen or block.tool_use_id in self._seen_tool_result_ids)
            and block.tool_use_id not in skip_tool_result_ids
            and self._artifact_only_reduction_worthwhile(block.text, tool_use_id=block.tool_use_id)
        ]
        # Results the model already read go first, largest first; results it
        # has not read are shrunk only when that is still not enough.
        blocks.sort(
            key=lambda block: (
                block.tool_use_id not in self._seen_tool_result_ids,
                -self.estimate_tokens(block.text),
            )
        )
        return blocks

    def _aggressively_reduce_tool_results(
        self,
        agent: Any,
        messages: list[dict[str, Any]],
        *,
        target_tokens: int,
        skip_tool_result_ids: set[str],
        preserve_recent: bool = True,
        require_seen: bool = True,
        reason: str = "active transcript exceeded aggressive inner-loop token budget",
    ) -> int:
        blocks = self._reducible_tool_blocks(
            messages,
            skip_tool_result_ids=skip_tool_result_ids,
            preserve_recent=preserve_recent,
            require_seen=require_seen,
        )

        reduced_count = 0
        for block in blocks:
            if self._message_token_count(messages, agent=agent) <= target_tokens:
                return reduced_count
            text = block.text
            verified_metadata = self._verified_replacement_metadata(
                text, tool_use_id=block.tool_use_id
            )
            artifact_path = (
                str(verified_metadata["artifact_manifest_path"])
                if verified_metadata is not None
                else None
            )
            if artifact_path is None:
                artifact_path = self._write_artifact(
                    agent=agent,
                    messages=messages,
                    tool_use_id=block.tool_use_id,
                    filter_name="artifact_only_context_reduction",
                    text=text,
                )
            raw_original_chars = (
                verified_metadata.get("original_chars") if isinstance(verified_metadata, dict) else None
            )
            raw_original_tokens = (
                verified_metadata.get("original_tokens") if isinstance(verified_metadata, dict) else None
            )
            replacement = self._build_replacement_text(
                filter_name="artifact_only_context_reduction",
                reason=reason,
                text=text,
                artifact_path=artifact_path,
                artifact_only=True,
                original_chars=(
                    raw_original_chars
                    if isinstance(raw_original_chars, int) and not isinstance(raw_original_chars, bool) and raw_original_chars > 0
                    else None
                ),
                original_tokens=(
                    raw_original_tokens
                    if isinstance(raw_original_tokens, int) and not isinstance(raw_original_tokens, bool) and raw_original_tokens > 0
                    else None
                ),
            )
            self._set_tool_text(messages, block, replacement)
            reduced_count += 1
        return reduced_count

    def _projected_pressure_metadata(
        self, event: BeforeModelCallEvent, *, projected_input_tokens: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        if not self._projected_pressure_enabled():
            return None
        raw_projected = (
            projected_input_tokens if projected_input_tokens is not None else getattr(event, "projected_input_tokens", None)
        )
        if raw_projected is None:
            return None
        try:
            projected_tokens = int(raw_projected)
        except (TypeError, ValueError):
            return None
        if projected_tokens <= 0:
            return None

        context_window_limit = self._projected_pressure_context_window_limit(event)
        if context_window_limit is None:
            return None
        threshold_ratio = self._projected_pressure_threshold_ratio()
        utilization = self._projected_pressure_utilization(
            event,
            projected_tokens=projected_tokens,
            context_window_limit=context_window_limit,
        )
        if utilization < threshold_ratio:
            return None
        target_ratio = self._projected_pressure_target_ratio(threshold_ratio)
        desired_projected_tokens = int(context_window_limit * target_ratio)
        required_reduction = max(
            0,
            math.ceil((utilization - target_ratio) * context_window_limit),
        )
        if required_reduction <= 0:
            return None

        messages = getattr(getattr(event, "agent", None), "messages", None)
        if not isinstance(messages, list) or not messages:
            return None
        current_message_tokens = self._message_token_count(messages, agent=event.agent)
        forced_target_message_tokens = max(0, current_message_tokens - required_reduction)
        return {
            "projected_input_tokens": projected_tokens,
            "context_window_limit": context_window_limit,
            "estimated_utilization": utilization,
            "threshold_ratio": threshold_ratio,
            "target_ratio": target_ratio,
            "desired_projected_tokens": desired_projected_tokens,
            "required_reduction_tokens": required_reduction,
            "current_message_tokens": current_message_tokens,
            "forced_target_message_tokens": forced_target_message_tokens,
        }

    def _projected_pressure_utilization(
        self,
        event: BeforeModelCallEvent,
        *,
        projected_tokens: int,
        context_window_limit: int,
    ) -> float:
        """Use the Strands model contract unless an operator fallback owns the limit."""

        model = getattr(getattr(event, "agent", None), "model", None)
        model_limit = self._positive_int(getattr(model, "context_window_limit", None))
        if model_limit == context_window_limit:
            return float(model.estimate_utilization(projected_tokens))

        # An explicit projected-pressure fallback is deliberately independent
        # of the model's own default-limit behavior. It is used only when the
        # model did not publish a usable context window.
        return projected_tokens / context_window_limit

    def _projected_pressure_config(self) -> Dict[str, Any]:
        value = self.config.get("projected_token_pressure")
        return dict(value) if isinstance(value, dict) else {}

    def _projected_pressure_enabled(self) -> bool:
        return bool(self._projected_pressure_config().get("enabled", True))

    def _projected_pressure_threshold_ratio(self) -> float:
        value = self._projected_pressure_config().get("threshold_ratio", 0.85)
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            self.logger.warning("Invalid projected_token_pressure.threshold_ratio=%r; using 0.85.", value)
            return 0.85
        if parsed <= 0 or parsed > 1:
            self.logger.warning("Invalid projected_token_pressure.threshold_ratio=%r; using 0.85.", value)
            return 0.85
        return parsed

    def _projected_pressure_target_ratio(self, threshold_ratio: float) -> float:
        value = self._projected_pressure_config().get("target_ratio", 0.75)
        fallback = min(0.75, max(0.01, threshold_ratio - 0.05))
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            self.logger.warning("Invalid projected_token_pressure.target_ratio=%r; using %s.", value, fallback)
            return fallback
        if parsed <= 0 or parsed >= threshold_ratio:
            self.logger.warning("Invalid projected_token_pressure.target_ratio=%r; using %s.", value, fallback)
            return fallback
        return parsed

    def _projected_pressure_context_window_limit(self, event: BeforeModelCallEvent) -> Optional[int]:
        model = getattr(getattr(event, "agent", None), "model", None)
        limit = getattr(model, "context_window_limit", None)
        parsed = self._positive_int(limit)
        if parsed is not None:
            return parsed
        fallback = self._positive_int(self._projected_pressure_config().get("fallback_context_window_tokens"))
        if fallback is not None:
            return fallback
        if not self._projected_pressure_missing_limit_warned:
            self._projected_pressure_missing_limit_warned = True
            self.logger.warning(
                "strategy=<filtered_tool_result_context.projected_token_pressure> "
                "context_window_limit missing; skipping projected-token pressure handling. "
                "Set llm.context_window_tokens or inner_loop_context.projected_token_pressure.fallback_context_window_tokens."
            )
        return None

    def _append_pressure_warning(
        self,
        messages: list[dict[str, Any]],
        *,
        invocation_state: Dict[str, Any],
        level: str,
        total_tokens: int,
        max_total: int,
        ratio: float,
    ) -> None:
        level_value = 2 if level == "aggressive" else 1
        request_state = invocation_state.setdefault("request_state", {})
        emitted = int(request_state.get(self._WARNING_KEY) or 0)
        if emitted >= level_value:
            return
        request_state[self._WARNING_KEY] = level_value
        percent = round((total_tokens / max_total) * 100, 1)
        warning = {
            "inner_loop_context_warning": True,
            "level": level,
            "message": (
                f"Active tool transcript is {percent}% of the configured inner-loop token budget "
                f"({total_tokens} / {max_total} estimated tokens). "
                "Narrow further retrieval, summarize current findings, or use artifact-backed inspection."
            ),
            "threshold_ratio": ratio,
            "current_tokens": total_tokens,
            "max_total_tokens": max_total,
            "strategy": "filtered_tool_result_context",
        }
        messages.append({"role": "user", "content": [{"text": json.dumps(warning, sort_keys=True)}]})

    def _append_projected_pressure_warning(
        self,
        messages: list[dict[str, Any]],
        *,
        invocation_state: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> None:
        request_state = invocation_state.setdefault("request_state", {})
        if request_state.get(self._PROJECTED_PRESSURE_WARNING_KEY):
            return
        request_state[self._PROJECTED_PRESSURE_WARNING_KEY] = True
        warning = {
            "inner_loop_context_warning": True,
            "level": "projected_pressure",
            "message": (
                "Projected model input is near the configured context window. Old artifact-backed tool results "
                "may be reduced before this model call."
            ),
            "projected_input_tokens": metadata.get("projected_input_tokens"),
            "context_window_limit": metadata.get("context_window_limit"),
            "estimated_utilization": metadata.get("estimated_utilization"),
            "threshold_ratio": metadata.get("threshold_ratio"),
            "target_ratio": metadata.get("target_ratio"),
            "strategy": "filtered_tool_result_context.projected_token_pressure",
        }
        messages.append({"role": "user", "content": [{"text": json.dumps(warning, sort_keys=True)}]})

    def _collect_tool_text_blocks(self, messages: Iterable[Mapping[str, Any]]) -> list[_ToolTextBlock]:
        blocks: list[_ToolTextBlock] = []
        for message_index, message in enumerate(messages):
            if self._is_system_message(message):
                continue
            for content_index, content in enumerate(message.get("content", []) or []):
                if not isinstance(content, dict) or "toolResult" not in content:
                    continue
                tool_result = content.get("toolResult")
                if not isinstance(tool_result, dict):
                    continue
                tool_use_id = str(tool_result.get("toolUseId") or "")
                for item_index, item in enumerate(tool_result.get("content", []) or []):
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        blocks.append(
                            _ToolTextBlock(
                                message_index=message_index,
                                content_index=content_index,
                                item_index=item_index,
                                tool_use_id=tool_use_id,
                                text=item["text"],
                            )
                        )
        return blocks

    def _set_tool_text(self, messages: list[dict[str, Any]], block: _ToolTextBlock, text: str) -> None:
        tool_result = messages[block.message_index]["content"][block.content_index]["toolResult"]
        tool_result["content"][block.item_index]["text"] = text

    def _write_artifact(
        self,
        *,
        agent: Any,
        messages: list[dict[str, Any]],
        tool_use_id: str,
        filter_name: str,
        text: str,
    ) -> str:
        """Save the full text where inspect_tool_result_artifact can open it; returns its manifest path."""

        stored = self.storage.write_artifact(
            result={"content": [{"text": text}]},
            identity=self.storage.identity_for(agent),
            tool_name=self._tool_name_for(messages, tool_use_id),
            tool_use_id=tool_use_id or "tool",
            reason=filter_name,
            details={"original_chars": len(text), "original_tokens": self.estimate_tokens(text)},
        )
        return str(stored["artifact_manifest_path"])

    @staticmethod
    def _tool_name_for(messages: list[dict[str, Any]], tool_use_id: str) -> str:
        from custom_agents._ports import TURN_CONTEXT_PORT

        runtime_agent = TURN_CONTEXT_PORT.require().get_agent_ref()
        resolve_name = None
        if runtime_agent is not None:
            from custom_agents.tool_loading import group_target_resolver

            resolve_name = group_target_resolver(runtime_agent)
        for message in messages:
            for content in message.get("content", []) or []:
                tool_use = content.get("toolUse") if isinstance(content, dict) else None
                if isinstance(tool_use, dict) and tool_use.get("toolUseId") == tool_use_id:
                    unwrapped = unwrap_tool_use(tool_use, resolve_name=resolve_name)
                    return unwrapped.name or str(tool_use.get("name") or "unknown")
        return "unknown"

    def _build_replacement_text(
        self,
        *,
        filter_name: str,
        reason: str,
        text: str,
        artifact_path: str,
        artifact_only: bool,
        original_chars: Optional[int] = None,
        original_tokens: Optional[int] = None,
    ) -> str:
        payload = build_hygiene_replacement_payload(
            filter_name=filter_name,
            reason=reason,
            text=text,
            artifact_path=artifact_path,
            estimate_tokens=self.estimate_tokens,
            preserve_head_tokens=(
                self._positive_int(self.config.get("preserve_head_tokens")) or DEFAULT_PRESERVE_HEAD_TOKENS
            ),
            preserve_tail_tokens=(
                self._positive_int(self.config.get("preserve_tail_tokens")) or DEFAULT_PRESERVE_TAIL_TOKENS
            ),
            artifact_only=artifact_only,
            original_chars=original_chars,
            original_tokens=original_tokens,
        )
        return json.dumps(payload, indent=2, sort_keys=True)

    def _verified_replacement_metadata(
        self, text: str, *, tool_use_id: str
    ) -> Optional[Dict[str, Any]]:
        """Return parsed replacement metadata only when its manifest exists under artifact_root for ``tool_use_id``."""

        parsed = parse_managed_replacement(text)
        if not isinstance(parsed, dict):
            return None
        raw_path = parsed.get("artifact_manifest_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        expected_tool_use_id = str(tool_use_id or "").strip()
        if not expected_tool_use_id:
            return None
        raw_root = getattr(self.storage, "artifact_root", None)
        if not isinstance(raw_root, (str, Path)):
            return None
        try:
            candidate_raw = Path(raw_path)
            if not candidate_raw.is_absolute():
                return None
            artifact_root = Path(raw_root).expanduser().resolve(strict=False)
            candidate = candidate_raw.resolve(strict=False)
            if (
                candidate.name != "manifest.json"
                or not candidate.is_relative_to(artifact_root)
                or not candidate.is_file()
            ):
                return None
            manifest = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError, RuntimeError, RecursionError):
            return None
        if not isinstance(manifest, dict) or str(manifest.get("tool_use_id") or "") != expected_tool_use_id:
            return None
        return parsed

    def _artifact_only_reduction_worthwhile(self, text: str, *, tool_use_id: str) -> bool:
        if self.estimate_tokens(text) > 250:
            return True
        parsed = self._verified_replacement_metadata(text, tool_use_id=tool_use_id)
        return bool(
            isinstance(parsed, dict)
            and (parsed.get("filtered_tool_result") or parsed.get("offloaded_tool_result"))
            and not parsed.get("artifact_only")
        )

    @staticmethod
    def _has_assistant_usage_baseline(messages: Any) -> bool:
        return isinstance(messages, list) and any(
            isinstance(m, Mapping) and str(m.get("role") or "").lower() == "assistant"
            and isinstance(meta := m.get("metadata"), Mapping) and bool(meta.get("usage"))
            for m in messages
        )

    @staticmethod
    def _is_system_message(message: Any) -> bool:
        return isinstance(message, dict) and str(message.get("role") or "").lower() == "system"

    def _maybe_replace_old_images(
        self, agent: Any, *, force_to_limit: bool, overflow_free_tokens: int = 0
    ) -> ImageReplacementSummary:
        raw_limit = self.config.get("max_images_per_request")
        max_images = None if raw_limit in (None, False, 0) else self._positive_int(raw_limit)
        summary = replace_old_context_images(
            getattr(agent, "messages", None),
            max_images=max_images,
            model=self._active_model(agent),
            force_to_limit=force_to_limit,
            overflow_free_tokens=overflow_free_tokens,
        )
        if summary.replaced_count > 0:
            self._pending_replaced_image_tokens_freed += max(0, summary.estimated_tokens_freed)
            self.logger.info(
                "event=context_images_replaced task_id=%s replaced_count=%s kept_count=%s "
                "total_before=%s limit=%s batch_size=%s estimated_tokens_freed=%s bytes_freed=%s",
                self.storage.identity_for(agent).get("task_id"),
                summary.replaced_count,
                summary.kept_count,
                summary.total_before,
                summary.limit,
                summary.batch_size,
                summary.estimated_tokens_freed,
                summary.bytes_freed,
            )
        return summary

    @staticmethod
    def _messages_without_media(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def _strip_block(block: Any) -> Any:
            if isinstance(block, dict) and isinstance(tr := block.get("toolResult"), dict) and isinstance(tr.get("content"), list):
                return {**block, "toolResult": {**tr, "content": [i for i in tr["content"] if not (isinstance(i, dict) and ("image" in i or "document" in i))]}}
            return block

        return [
            {**m, "content": [_strip_block(b) for b in c if not (isinstance(b, dict) and ("image" in b or "document" in b))]}
            if isinstance(c := m.get("content"), list)
            else m
            for m in messages
        ]

    def _active_model(self, agent: Any = None) -> Any:
        return getattr(agent, "model", None) or self.model

    def _message_token_count(self, messages: list[dict[str, Any]], agent: Any = None) -> int:
        return count_message_tokens(self._active_model(agent), messages)

    def estimate_tokens(self, text: str, agent: Any = None) -> int:
        return count_text_tokens(self._active_model(agent), text)

    @staticmethod
    def _positive_int(value: Any) -> Optional[int]:
        return positive_int(value)

    @staticmethod
    def _bounded_ratio(value: Any, *, default: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return min(1.0, max(0.01, parsed))
