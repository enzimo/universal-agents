"""Deterministic native alternating (user, assistant) history projection from SQL.

Projects completed model-visible conversation turns and compacted context-epoch
boundaries directly into alternating Strands ``Message`` pairs so the Layer-3
history prefix stays append-only and byte-identical across consecutive turns,
restarts, and worker handovers.

Design invariants:
- No sliding ``[full] -> [summary]`` boundary shifts and no silent tail cutoff:
  every post-epoch completed turn stays in its canonical full representation
  until batch compaction moves the epoch boundary forward.
- Unfinished earlier turns stay out of Layer 3 while in flight and are returned
  separately for a fenced, uncached Layer-5 notice so partial output never enters
  the cached prefix. When a delayed parallel turn finishes later, it is placed at
  its chronological ``turn_index`` position (preserving turn order at the cost of
  at most one cache prefix miss for that late completion).
- Budget and safety-cap trimming drop oldest turns in quantized steps against a
  fixed history limit derived from the hard context limit (dropping additional
  steps only if a turn would otherwise exceed the hard limit), and emit any
  omission notice in Layer 5 (uncached) rather than prepending before Layer 3.
- The current turn's Block 0 and Layer-3 past user turns share
  ``format_canonical_user_turn_text`` so the prefix stays byte-identical across turns.
- Completed assistant answers are emitted as plain assistant text (with any
  ``<context_delta>`` tags neutralized) so native assistant turns neither teach
  quote-fence formatting nor mark the model's own prior replies as untrusted.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import logging
from typing import Any, Optional

from default_values import AGENT_DEFAULTS
from custom_agents.context_engine.layer2_snapshot import neutralize_context_delta_tags
from custom_agents.context_engine.topic_state import render_topic_checkpoint_markdown
from custom_agents.prompt_context_sanitization import extract_display_request_text
from custom_agents.saved_output_retention import SavedOutputRetention, with_deleted_outputs_marked
from custom_agents.token_estimation import estimate_tokens
from custom_agents.verified_sender import render_fenced_message_content
from storage.conversation_repository import is_memory_review_turn
from ua_kernel.conversation_delivery_states import MODEL_VISIBLE_TIMER_DELIVERY_STATES

_LOGGER = logging.getLogger(__name__)
_THREAD_DEFAULTS = AGENT_DEFAULTS.context_engine.value["thread_window"]
_UNSET: Any = object()

TERMINAL_HISTORY_TURN_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})
DEFAULT_HISTORY_TRIM_STEP_TURNS = 4
DEFAULT_MAX_UNCOMPACTED_TURNS = 2000
_FALLBACK_PAGE_SIZE = 256


@dataclass
class NativeHistoryConfig:
    max_turns_to_load: Optional[int] = None
    max_uncompacted_turns: int = DEFAULT_MAX_UNCOMPACTED_TURNS
    trim_step_turns: int = DEFAULT_HISTORY_TRIM_STEP_TURNS
    omitted_notice_enabled: bool = bool(_THREAD_DEFAULTS.get("omitted_notice_enabled", True))
    include_turn_ids: bool = bool(_THREAD_DEFAULTS.get("include_turn_ids", True))
    retrieval_tool_hint: bool = bool(_THREAD_DEFAULTS.get("retrieval_tool_hint", True))
    saved_outputs: SavedOutputRetention | None = None


@dataclass
class ProjectedNativeHistory:
    messages: list[dict[str, Any]] = field(default_factory=list)
    visible_turn_count: int = 0
    omitted_turn_count: int = 0
    unfinished_turns: list[dict[str, Any]] = field(default_factory=list)
    post_epoch_terminal_turns: list[dict[str, Any]] = field(default_factory=list)
    omitted_notice: str = ""
    unfinished_notice: str = ""
    available_tokens: Optional[int] = None
    estimated_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def render_transcript_preview(self) -> str:
        """Flatten native messages for debug dumps and text-only token inspection."""
        parts: list[str] = []
        for msg in self.messages:
            role = str(msg.get("role") or "user").capitalize()
            blocks = msg.get("content") or ()
            text = "\n".join(
                str(block.get("text") or "")
                for block in blocks
                if isinstance(block, Mapping) and "text" in block
            ).strip()
            if text:
                parts.append(f"{role}:\n{text}")
        return "\n\n".join(parts)


def format_canonical_user_turn_text(
    problem_text: Any,
    *,
    task_id: Optional[str] = None,
    include_turn_ids: bool = True,
) -> str:
    """Format a user turn canonically so Block 0 on turn t matches Layer 3 on turn t+1 byte-for-byte."""

    display_text = extract_display_request_text(str(problem_text or "")).strip()
    fenced = render_fenced_message_content(
        display_text,
        label="USER MESSAGE",
        empty_placeholder="(no user text stored)",
    )
    clean_task_id = str(task_id or "").strip()
    if include_turn_ids and clean_task_id:
        return f"[Turn task_id={clean_task_id}]\n{fenced}"
    return fenced


def format_canonical_assistant_turn_text(
    final_answer_text: Any,
    *,
    artifacts: Sequence[Mapping[str, Any]] = (),
    saved_outputs: SavedOutputRetention | None = None,
) -> str:
    """Format a completed assistant turn canonically as plain assistant text for native Layer-3 history."""

    clean_answer = str(final_answer_text or "").strip()
    body = clean_answer or "(no assistant answer stored)"
    artifact_items: list[str] = []
    artifact_list = list(artifacts or ())
    for artifact in with_deleted_outputs_marked(artifact_list[:5], saved_outputs):
        if not isinstance(artifact, Mapping):
            continue
        artifact_type = artifact.get("artifact_type") or artifact.get("type") or "artifact"
        storage_path = artifact.get("storage_path") or artifact.get("path") or "(path unavailable)"
        # Keep only artifact type and storage path in native assistant messages so untrusted
        # external tool output summaries are never replayed unfenced in the assistant's voice.
        artifact_items.append(f"{artifact_type}: {storage_path}")
    if len(artifact_list) > 5:
        artifact_items.append(f"+{len(artifact_list) - 5} more omitted")
    rendered = f"{body}\n\n[Saved turn outputs: {'; '.join(artifact_items)}]" if artifact_items else body
    return neutralize_context_delta_tags(rendered)


class NativeHistoryProjector:
    """Project durable conversation turns and context epochs into native alternating messages."""

    def __init__(
        self,
        *,
        config: NativeHistoryConfig | None = None,
        estimate_tokens_fn: Callable[[str], int] | None = None,
    ) -> None:
        self.config = config or NativeHistoryConfig()
        self.estimate_tokens = estimate_tokens_fn or estimate_tokens

    def project(
        self,
        *,
        store: Any,
        conversation_id: str,
        latest_epoch: Any = _UNSET,
        exclude_task_id: str | None = None,
        available_tokens: int | None = None,
        stable_budget_tokens: int | None = None,
    ) -> ProjectedNativeHistory:
        if store is None or not conversation_id:
            return ProjectedNativeHistory(available_tokens=available_tokens)

        epoch = (
            self._load_latest_epoch(store, conversation_id=conversation_id)
            if latest_epoch is _UNSET
            else (latest_epoch if isinstance(latest_epoch, Mapping) else None)
        )
        epoch_through_turn = int((epoch or {}).get("through_turn_index") or 0)
        terminal_turns, unfinished_turns, duplicate_task_ids = load_post_epoch_turns(
            store,
            conversation_id=conversation_id,
            epoch_through_turn=epoch_through_turn,
            exclude_task_id=exclude_task_id,
            config=self.config,
        )
        if duplicate_task_ids:
            _LOGGER.warning(
                "conversation_id=<%s>, duplicate_task_ids=<%s> | duplicate conversation turns removed before projection",
                conversation_id,
                ",".join(duplicate_task_ids),
            )

        epoch_pair = self._build_epoch_pair(epoch)
        if not terminal_turns and not epoch_pair and not unfinished_turns:
            return ProjectedNativeHistory(available_tokens=available_tokens)

        turn_pairs: list[tuple[dict[str, Any], list[dict[str, Any]], int]] = []
        for turn in terminal_turns:
            pair = self._build_turn_pair(turn)
            pair_tokens = self._pair_tokens(pair)
            turn_pairs.append((turn, pair, pair_tokens))

        epoch_tokens = self._pair_tokens(epoch_pair) if epoch_pair else 0
        step = max(1, int(self.config.trim_step_turns or DEFAULT_HISTORY_TRIM_STEP_TURNS))

        omitted_turns: list[dict[str, Any]] = []
        epoch_omitted = False
        kept_turn_pairs = list(turn_pairs)
        total_tokens = epoch_tokens + sum(item[2] for item in kept_turn_pairs)

        # Quantized safety cap on uncompacted turn count: drops oldest turns in fixed steps
        # and accounts for every dropped turn in omitted_turns and omitted_notice.
        turn_cap = self._effective_turn_cap()
        if turn_cap is not None and len(kept_turn_pairs) > turn_cap:
            excess = len(kept_turn_pairs) - turn_cap
            steps_needed = (excess + step - 1) // step
            drop_count = min(steps_needed * step, max(0, len(kept_turn_pairs) - 1))
            if drop_count > 0:
                dropped = kept_turn_pairs[:drop_count]
                kept_turn_pairs = kept_turn_pairs[drop_count:]
                omitted_turns.extend(item[0] for item in dropped)
                total_tokens -= sum(item[2] for item in dropped)

        # Apply token budget trimming: trim against the fixed stable history budget first
        # (so variable Layer-5 sections never oscillate the prefix boundary), then drop
        # additional quantized steps only if the turn would otherwise overflow available_tokens.
        budget_targets: list[int] = []
        if stable_budget_tokens is not None:
            budget_targets.append(max(0, int(stable_budget_tokens)))
        if available_tokens is not None:
            hard_avail = max(0, int(available_tokens))
            if not budget_targets or hard_avail < budget_targets[-1]:
                budget_targets.append(hard_avail)

        for target_budget in budget_targets:
            if total_tokens <= target_budget:
                continue
            while kept_turn_pairs and total_tokens > target_budget:
                drop_count = min(step, len(kept_turn_pairs))
                # Preserve the newest turn on the first trim if dropping a smaller chunk fits.
                if drop_count == len(kept_turn_pairs) and len(kept_turn_pairs) > 1:
                    drop_count = len(kept_turn_pairs) - 1
                dropped = kept_turn_pairs[:drop_count]
                kept_turn_pairs = kept_turn_pairs[drop_count:]
                omitted_turns.extend(item[0] for item in dropped)
                total_tokens -= sum(item[2] for item in dropped)
                if len(kept_turn_pairs) == 1 and total_tokens > target_budget:
                    if epoch_pair and not epoch_omitted and (total_tokens - epoch_tokens) <= target_budget:
                        epoch_omitted = True
                        total_tokens -= epoch_tokens
                        break
                    last_dropped = kept_turn_pairs.pop(0)
                    omitted_turns.append(last_dropped[0])
                    total_tokens -= last_dropped[2]
            if epoch_pair and not epoch_omitted and total_tokens > target_budget:
                epoch_omitted = True
                total_tokens -= epoch_tokens

        messages: list[dict[str, Any]] = []
        if epoch_pair and not epoch_omitted:
            messages.extend(epoch_pair)
        for _turn, pair, _tok in kept_turn_pairs:
            messages.extend(pair)

        omitted_notice = ""
        if self.config.omitted_notice_enabled:
            notices: list[str] = []
            if epoch_omitted and epoch:
                notices.append(self._render_epoch_omitted_notice(epoch))
            if omitted_turns:
                notices.append(
                    self._render_omitted_turns_notice(
                        conversation_id=conversation_id,
                        omitted=omitted_turns,
                        epoch=epoch if epoch_pair else None,
                    )
                )
            omitted_notice = "\n".join(n for n in notices if n)

        unfinished_notice = self._render_unfinished_turns_notice(unfinished_turns)

        return ProjectedNativeHistory(
            messages=messages,
            visible_turn_count=len(kept_turn_pairs),
            omitted_turn_count=len(omitted_turns),
            unfinished_turns=unfinished_turns,
            post_epoch_terminal_turns=terminal_turns,
            omitted_notice=omitted_notice,
            unfinished_notice=unfinished_notice,
            available_tokens=available_tokens,
            estimated_tokens=total_tokens,
            metadata={
                "conversation_id": conversation_id,
                "total_visible_turns": len(terminal_turns),
                "selected_turn_indexes": [int(item[0].get("turn_index") or 0) for item in kept_turn_pairs],
                "selected_task_ids": [str(item[0].get("task_id") or "") for item in kept_turn_pairs],
                "omitted_turn_indexes": sorted(int(t.get("turn_index") or 0) for t in omitted_turns),
                "unfinished_task_ids": [str(t.get("task_id") or "") for t in unfinished_turns],
                "duplicate_turn_count": len(duplicate_task_ids),
                "duplicate_task_ids": duplicate_task_ids,
                "context_epoch_id": (epoch or {}).get("context_epoch_id"),
                "epoch_through_turn_index": epoch_through_turn,
                "epoch_included": bool(epoch_pair and not epoch_omitted),
                "epoch_omitted": epoch_omitted,
                "stable_budget_tokens": stable_budget_tokens,
            },
        )

    def _effective_turn_cap(self) -> Optional[int]:
        caps: list[int] = []
        if self.config.max_uncompacted_turns and self.config.max_uncompacted_turns > 0:
            caps.append(int(self.config.max_uncompacted_turns))
        if self.config.max_turns_to_load is not None and int(self.config.max_turns_to_load) > 0:
            caps.append(int(self.config.max_turns_to_load))
        return min(caps) if caps else None

    def _load_latest_epoch(self, store: Any, *, conversation_id: str) -> dict[str, Any] | None:
        if hasattr(store, "get_latest_context_epoch"):
            return store.get_latest_context_epoch(conversation_id)
        return None

    def _load_turns(
        self,
        store: Any,
        *,
        conversation_id: str,
        after_turn_index: int = 0,
    ) -> list[dict[str, Any]]:
        if hasattr(store, "get_recent_turns"):
            # Load all uncompacted turns after the epoch (no silent sliding tail cutoff).
            kwargs: dict[str, Any] = {
                "limit": None,
                "include_pending_delivery": False,
            }
            if after_turn_index > 0:
                kwargs["after_turn_index"] = after_turn_index
            return list(store.get_recent_turns(conversation_id, **kwargs) or [])
        if hasattr(store, "get_conversation_turns"):
            explicit_limit = (
                int(self.config.max_turns_to_load)
                if self.config.max_turns_to_load is not None and int(self.config.max_turns_to_load) > 0
                else None
            )
            start = after_turn_index + 1 if after_turn_index > 0 else 1
            if explicit_limit is not None:
                return list(
                    store.get_conversation_turns(
                        conversation_id=conversation_id,
                        start_turn=start,
                        limit=explicit_limit,
                    )
                    or []
                )
            collected: list[dict[str, Any]] = []
            cursor = start
            max_total = max(
                _FALLBACK_PAGE_SIZE,
                int(self.config.max_uncompacted_turns or DEFAULT_MAX_UNCOMPACTED_TURNS) * 2,
            )
            while len(collected) < max_total:
                batch = list(
                    store.get_conversation_turns(
                        conversation_id=conversation_id,
                        start_turn=cursor,
                        limit=_FALLBACK_PAGE_SIZE,
                    )
                    or []
                )
                if not batch:
                    break
                collected.extend(batch)
                if len(batch) < _FALLBACK_PAGE_SIZE:
                    break
                max_seen = max((int(item.get("turn_index") or 0) for item in batch), default=0)
                if max_seen < cursor:
                    break
                cursor = max_seen + 1
            return collected
        return []

    @staticmethod
    def _dedupe_turns(turns: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        seen: set[tuple[Any, ...]] = set()
        kept_reversed: list[dict[str, Any]] = []
        duplicate_task_ids: list[str] = []
        for turn in reversed(turns):
            task_id = str(turn.get("task_id") or "").strip()
            if task_id:
                identity: tuple[Any, ...] = ("task_id", task_id)
            else:
                identity = (
                    "fallback",
                    int(turn.get("turn_index") or 0),
                    str(turn.get("problem_text") or ""),
                    str(turn.get("final_answer_text") or ""),
                )
            if identity in seen:
                duplicate_task_ids.append(task_id or f"turn_index:{int(turn.get('turn_index') or 0)}")
                continue
            seen.add(identity)
            kept_reversed.append(turn)
        return list(reversed(kept_reversed)), sorted(set(duplicate_task_ids))

    @staticmethod
    def _is_model_visible_turn(turn: Mapping[str, Any]) -> bool:
        if is_memory_review_turn(turn):
            return False
        if (
            turn.get("requester_type") == "timer_req"
            and turn.get("delivery_state") not in MODEL_VISIBLE_TIMER_DELIVERY_STATES
        ):
            return False
        return True

    @staticmethod
    def _is_terminal_turn(turn: Mapping[str, Any]) -> bool:
        status = str(turn.get("task_status") or "").strip().lower()
        if status in TERMINAL_HISTORY_TURN_STATUSES:
            return True
        if not status and str(turn.get("final_answer_text") or "").strip():
            return True
        return False

    def _build_epoch_pair(self, epoch: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        if not epoch:
            return []
        through_turn = int(epoch.get("through_turn_index") or 0)
        summary = str(epoch.get("summary_markdown") or "").strip()
        if not summary:
            summary_json = epoch.get("summary_json") if isinstance(epoch.get("summary_json"), Mapping) else {}
            summary = str(summary_json.get("summary_markdown") or "").strip()
        if not summary:
            topic_states = epoch.get("topic_states")
            if isinstance(topic_states, Mapping) and topic_states.get("topics"):
                summary = render_topic_checkpoint_markdown(topic_states).strip()
        # A snapshot-init placeholder epoch has through_turn_index=0 and no summary -> emit no history pair.
        if through_turn <= 0 and not summary:
            return []
        if not summary:
            summary = "(epoch summary unavailable; use context epoch tools for details)"
        epoch_id = str(epoch.get("context_epoch_id") or "")
        preserved_start = int(epoch.get("preserved_suffix_start_turn") or max(1, through_turn + 1))
        breadcrumb_line = ""
        manifest = epoch.get("rehydration_manifest")
        if isinstance(manifest, Mapping):
            raw_crumbs = manifest.get("dream_breadcrumbs")
            if isinstance(raw_crumbs, list) and raw_crumbs:
                crumb_parts: list[str] = []
                for item in raw_crumbs[:10]:
                    if not isinstance(item, Mapping):
                        continue
                    tid = str(item.get("topic_id") or "").strip()
                    eps = [str(e).strip() for e in (item.get("episode_ids") or ()) if str(e or "").strip()]
                    if tid and eps:
                        crumb_parts.append(f"[{tid}] (episodes: {', '.join(eps[:5])})")
                    elif tid:
                        crumb_parts.append(f"[{tid}]")
                if crumb_parts:
                    breadcrumb_line = "Topic breadcrumbs: " + "; ".join(crumb_parts)
        header_lines = [
            f"[Compacted Conversation Context — Epoch {epoch_id}, through turn {through_turn}, suffix starts at turn {preserved_start}]",
        ]
        if breadcrumb_line:
            header_lines.append(breadcrumb_line)
        header_lines.append(render_fenced_message_content(summary, label="CONTEXT EPOCH SUMMARY"))
        user_text = "\n".join(header_lines)
        assistant_text = (
            f"Understood. I will treat compacted context epoch {epoch_id} as the baseline "
            f"through turn {through_turn} and continue from turn {preserved_start}."
        )
        return [
            {"role": "user", "content": [{"text": user_text}]},
            {"role": "assistant", "content": [{"text": assistant_text}]},
        ]

    def _build_turn_pair(self, turn: Mapping[str, Any]) -> list[dict[str, Any]]:
        task_id = str(turn.get("task_id") or "").strip() or None
        user_text = format_canonical_user_turn_text(
            turn.get("problem_text") or "",
            task_id=task_id,
            include_turn_ids=self.config.include_turn_ids,
        )
        artifacts = turn.get("artifact_summary") or turn.get("tool_artifact_manifest") or ()
        assistant_text = format_canonical_assistant_turn_text(
            turn.get("final_answer_text") or "",
            artifacts=artifacts if isinstance(artifacts, Sequence) else (),
            saved_outputs=self.config.saved_outputs,
        )
        return [
            {"role": "user", "content": [{"text": user_text}]},
            {"role": "assistant", "content": [{"text": assistant_text}]},
        ]

    def _pair_tokens(self, pair: Sequence[Mapping[str, Any]]) -> int:
        total = 0
        for msg in pair:
            for block in msg.get("content") or ():
                if isinstance(block, Mapping) and "text" in block:
                    total += self.estimate_tokens(str(block.get("text") or ""))
        return total

    @staticmethod
    def _render_epoch_omitted_notice(epoch: Mapping[str, Any]) -> str:
        return (
            "[Context epoch summary omitted because the history budget is exhausted. "
            f"Use get_context_epoch(context_epoch_id=\"{epoch.get('context_epoch_id')}\") "
            "to inspect the compacted boundary.]"
        )

    def _render_omitted_turns_notice(
        self,
        *,
        conversation_id: str,
        omitted: Sequence[Mapping[str, Any]],
        epoch: Mapping[str, Any] | None = None,
    ) -> str:
        omitted_indexes = sorted(int(turn.get("turn_index") or 0) for turn in omitted)
        first_turn = omitted_indexes[0] if omitted_indexes else 1
        last_turn = omitted_indexes[-1] if omitted_indexes else first_turn
        notice = (
            f"[History trimmed: {len(omitted)} older completed turn(s) "
            f"({first_turn}-{last_turn}) were omitted from this prompt to stay within the context budget."
        )
        if epoch:
            notice += (
                f" Earlier turns through {epoch.get('through_turn_index')} are represented by "
                f"context epoch {epoch.get('context_epoch_id')}."
            )
        if self.config.retrieval_tool_hint:
            notice += (
                f' Use get_conversation_context_slice(conversation_id="{conversation_id}", '
                f'start_turn={first_turn}, limit={len(omitted)}, mode="summary") to inspect them if needed.'
            )
        return f"{notice}]"

    @staticmethod
    def _render_unfinished_turns_notice(unfinished_turns: Sequence[Mapping[str, Any]]) -> str:
        if not unfinished_turns:
            return ""
        lines = ["[In-Progress Earlier Turns (excluded from cached history until finished)]"]
        for turn in unfinished_turns[:6]:
            t_idx = int(turn.get("turn_index") or 0)
            task_id = str(turn.get("task_id") or "unknown")
            status = str(turn.get("task_status") or "in_progress")
            raw_preview = extract_display_request_text(str(turn.get("problem_text") or "")).strip()
            preview = neutralize_context_delta_tags(raw_preview)[:120]
            fenced_preview = render_fenced_message_content(
                preview,
                label="UNFINISHED TURN PREVIEW",
                empty_placeholder="(empty)",
            )
            lines.append(f"- Turn {t_idx} (task_id={task_id}, status={status}):\n{fenced_preview}")
        if len(unfinished_turns) > 6:
            lines.append(f"- {len(unfinished_turns) - 6} additional in-progress turn(s) omitted.")
        return "\n".join(lines)


def load_post_epoch_turns(
    store: Any,
    *,
    conversation_id: str,
    epoch_through_turn: int = 0,
    exclude_task_id: Optional[str] = None,
    config: Optional[NativeHistoryConfig] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Load, deduplicate, and classify model-visible post-epoch turns identically to NativeHistoryProjector.

    Returns ``(terminal_turns, unfinished_turns, duplicate_task_ids)`` with
    ``include_pending_delivery=False`` so undelivered scheduled replies stay hidden
    from both Layer-3 projection and pre-turn topic resolution.
    """
    projector = NativeHistoryProjector(config=config)
    turns = projector._load_turns(  # noqa: SLF001 - shared read-only turn selection helper
        store,
        conversation_id=conversation_id,
        after_turn_index=epoch_through_turn,
    )
    turns, duplicate_task_ids = projector._dedupe_turns(turns)  # noqa: SLF001
    eligible_turns = [
        turn
        for turn in turns
        if turn.get("task_id") != exclude_task_id
        and projector._is_model_visible_turn(turn)  # noqa: SLF001
        and int(turn.get("turn_index") or 0) > epoch_through_turn
    ]
    terminal_turns: list[dict[str, Any]] = []
    unfinished_turns: list[dict[str, Any]] = []
    for turn in eligible_turns:
        if projector._is_terminal_turn(turn):  # noqa: SLF001
            terminal_turns.append(turn)
        else:
            unfinished_turns.append(turn)
    return terminal_turns, unfinished_turns, duplicate_task_ids


__all__ = [
    "DEFAULT_HISTORY_TRIM_STEP_TURNS",
    "DEFAULT_MAX_UNCOMPACTED_TURNS",
    "NativeHistoryConfig",
    "NativeHistoryProjector",
    "ProjectedNativeHistory",
    "TERMINAL_HISTORY_TURN_STATUSES",
    "format_canonical_assistant_turn_text",
    "format_canonical_user_turn_text",
    "load_post_epoch_turns",
]
