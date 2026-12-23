"""Clarity-capped, workload-aware watermark batch compaction policy.

Replaces sliding 1-turn-at-a-time compaction with hysteresis batch compaction:
- Clarity ceilings cap Layer-3 active history at 24K-32K tokens for small/local
  models and 40K-48K tokens for frontier models regardless of raw 200K-1M windows.
- Separate trigger and target watermarks for both tokens and turn counts ensure
  compaction fires in batches so cached prefixes remain untouched between batches.
- Only contiguous completed turns strictly before the first unfinished turn are
  eligible for compaction (unfinished parallel turns are never skipped over).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from custom_agents.context_engine.native_history import TERMINAL_HISTORY_TURN_STATUSES

SMALL_CONTEXT_WINDOW_THRESHOLD = 64_000
VALID_WORKLOAD_PROFILES: frozenset[str] = frozenset(
    {"chat", "objective", "coding", "research", "operations"}
)


@dataclass(frozen=True)
class WatermarkThresholds:
    """Resolved trigger/target watermarks for one conversation compaction check."""

    workload_profile: str
    model_tier: str
    trigger_tokens: int
    target_tokens: int
    trigger_turns: int
    target_turns: int
    min_recent_turns: int
    min_batch_turns: int
    hard_limit_tokens: int = 128_000


@dataclass(frozen=True)
class BatchCompactionPlan:
    """Result of evaluating whether and which contiguous completed turns to compact."""

    should_compact: bool
    reason: str
    thresholds: WatermarkThresholds
    active_history_tokens: int
    eligible_turn_count: int
    blocked_by_unfinished_turn_index: Optional[int]
    turns_to_compact: tuple[dict[str, Any], ...]
    preserved_turns: tuple[dict[str, Any], ...]


# (trigger_tokens, target_tokens, trigger_turns, target_turns, min_batch_turns)
_SMALL_PROFILES: dict[str, tuple[int, int, int, int, int]] = {
    "chat": (24_000, 10_000, 16, 6, 4),
    "objective": (28_000, 12_000, 20, 8, 4),
    "coding": (32_000, 14_000, 24, 8, 4),
    "research": (28_000, 12_000, 18, 6, 4),
    "operations": (20_000, 8_000, 14, 4, 4),
}
_FRONTIER_PROFILES: dict[str, tuple[int, int, int, int, int]] = {
    "chat": (40_000, 16_000, 20, 8, 6),
    "objective": (44_000, 18_000, 24, 8, 6),
    "coding": (48_000, 20_000, 28, 10, 6),
    "research": (44_000, 18_000, 22, 8, 6),
    "operations": (32_000, 12_000, 16, 6, 4),
}


def normalize_workload_profile(raw: Optional[str]) -> str:
    cleaned = str(raw or "chat").strip().lower()
    return cleaned if cleaned in VALID_WORKLOAD_PROFILES else "chat"


def resolve_watermark_thresholds(
    *,
    context_window_tokens: int,
    workload_profile: str = "chat",
    trigger_ratio: float = 0.75,
    target_ratio: float = 0.50,
    min_recent_turns: int = 3,
    max_recent_turns: Optional[int] = None,
    trigger_turn_count: Optional[int] = None,
    target_recent_turns: Optional[int] = None,
    max_active_history_tokens: Optional[int] = None,
    target_active_history_tokens: Optional[int] = None,
    min_batch_turns: Optional[int] = None,
) -> WatermarkThresholds:
    """Resolve clarity-capped trigger and target watermarks for tokens and turns."""

    profile = normalize_workload_profile(workload_profile)
    window = max(1, int(context_window_tokens or 128_000))
    is_small = window <= SMALL_CONTEXT_WINDOW_THRESHOLD
    model_tier = "small" if is_small else "frontier"
    table = _SMALL_PROFILES if is_small else _FRONTIER_PROFILES
    base_trig_tok, base_targ_tok, base_trig_turns, base_targ_turns, base_min_batch = table[profile]

    ratio_trig_tok = max(1, int(window * max(0.01, float(trigger_ratio or 0.75))))
    ratio_targ_tok = max(1, int(window * max(0.01, float(target_ratio or 0.50))))

    if max_active_history_tokens is not None and int(max_active_history_tokens) > 0:
        eff_trig_tok = min(int(max_active_history_tokens), ratio_trig_tok)
    else:
        eff_trig_tok = min(base_trig_tok, ratio_trig_tok)

    if target_active_history_tokens is not None and int(target_active_history_tokens) > 0:
        eff_targ_tok = min(int(target_active_history_tokens), ratio_targ_tok)
    else:
        eff_targ_tok = min(base_targ_tok, ratio_targ_tok)
    eff_targ_tok = min(eff_targ_tok, max(1, eff_trig_tok - 1))

    eff_min_recent = max(1, int(min_recent_turns or 1))

    # Separate trigger vs target turn counts while honoring explicit operator/test caps.
    if trigger_turn_count is not None and int(trigger_turn_count) > 0:
        eff_trig_turns = int(trigger_turn_count) + 1
    elif max_recent_turns is not None and int(max_recent_turns) > 0:
        eff_trig_turns = int(max_recent_turns) + 1
    else:
        eff_trig_turns = max(base_trig_turns, eff_min_recent + 2)

    if target_recent_turns is not None and int(target_recent_turns) > 0:
        eff_targ_turns = max(eff_min_recent, int(target_recent_turns))
    elif max_recent_turns is not None and int(max_recent_turns) > 0 and int(max_recent_turns) < base_targ_turns:
        eff_targ_turns = max(eff_min_recent, min(int(max_recent_turns), max(eff_min_recent, eff_trig_turns - 2)))
    else:
        eff_targ_turns = max(eff_min_recent, min(base_targ_turns, max(eff_min_recent, eff_trig_turns - 2)))

    if min_batch_turns is not None and int(min_batch_turns) > 0:
        eff_min_batch = int(min_batch_turns)
    else:
        span = max(1, eff_trig_turns - eff_targ_turns)
        eff_min_batch = min(base_min_batch, span)

    return WatermarkThresholds(
        workload_profile=profile,
        model_tier=model_tier,
        trigger_tokens=eff_trig_tok,
        target_tokens=eff_targ_tok,
        trigger_turns=eff_trig_turns,
        target_turns=eff_targ_turns,
        min_recent_turns=eff_min_recent,
        min_batch_turns=max(1, eff_min_batch),
        hard_limit_tokens=window,
    )


def _is_terminal_turn(turn: Mapping[str, Any]) -> bool:
    status = str(turn.get("task_status") or "").strip().lower()
    if status in TERMINAL_HISTORY_TURN_STATUSES:
        return True
    if not status and str(turn.get("final_answer_text") or "").strip():
        return True
    return False


def contiguous_completed_prefix(
    turns: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], Optional[int]]:
    """Return the longest contiguous prefix of completed turns before the first unfinished turn."""

    ordered = sorted(
        (dict(t) for t in turns),
        key=lambda item: (int(item.get("turn_index") or 0), str(item.get("task_id") or "")),
    )
    prefix: list[dict[str, Any]] = []
    for turn in ordered:
        if not _is_terminal_turn(turn):
            return prefix, int(turn.get("turn_index") or 0) or None
        prefix.append(turn)
    return prefix, None


def select_compaction_batch(
    *,
    turns: Sequence[Mapping[str, Any]],
    thresholds: WatermarkThresholds,
    estimate_turn_tokens: Callable[[Mapping[str, Any]], int],
    base_tokens: int = 0,
    force: bool = False,
) -> BatchCompactionPlan:
    """Decide whether to compact and pick a hysteresis batch stopping before any unfinished turn."""

    eligible, blocked_turn_idx = contiguous_completed_prefix(turns)
    per_turn_tokens = [max(1, int(estimate_turn_tokens(turn))) for turn in eligible]
    active_tokens = max(0, int(base_tokens)) + sum(per_turn_tokens)

    if not eligible:
        return BatchCompactionPlan(
            should_compact=False,
            reason="no_completed_turns",
            thresholds=thresholds,
            active_history_tokens=active_tokens,
            eligible_turn_count=0,
            blocked_by_unfinished_turn_index=blocked_turn_idx,
            turns_to_compact=(),
            preserved_turns=(),
        )

    over_tokens = active_tokens > thresholds.trigger_tokens
    over_turns = len(eligible) >= thresholds.trigger_turns
    if not (force or over_tokens or over_turns):
        return BatchCompactionPlan(
            should_compact=False,
            reason="below_watermarks",
            thresholds=thresholds,
            active_history_tokens=active_tokens,
            eligible_turn_count=len(eligible),
            blocked_by_unfinished_turn_index=blocked_turn_idx,
            turns_to_compact=(),
            preserved_turns=tuple(eligible),
        )

    # Preserve at least min_recent_turns unless manual force compaction asks to roll up all completed turns.
    min_keep = 0 if force and len(eligible) <= thresholds.min_recent_turns else thresholds.min_recent_turns
    max_compactable = max(0, len(eligible) - min_keep)
    if max_compactable <= 0:
        return BatchCompactionPlan(
            should_compact=False,
            reason="minimum_recent_only",
            thresholds=thresholds,
            active_history_tokens=active_tokens,
            eligible_turn_count=len(eligible),
            blocked_by_unfinished_turn_index=blocked_turn_idx,
            turns_to_compact=(),
            preserved_turns=tuple(eligible),
        )

    # Choose batch size to bring remaining turns down to BOTH target_tokens and target_turns.
    if force:
        target_keep = min(len(eligible), min_keep) if len(eligible) <= thresholds.target_turns else thresholds.target_turns
        batch_len = max(1, min(max_compactable, len(eligible) - target_keep))
    else:
        batch_len = 0
        remaining_tokens = active_tokens
        remaining_turns = len(eligible)
        while batch_len < max_compactable and (
            remaining_tokens > thresholds.target_tokens
            or remaining_turns > thresholds.target_turns
            or (over_turns and remaining_turns >= thresholds.trigger_turns)
        ):
            remaining_tokens -= per_turn_tokens[batch_len]
            remaining_turns -= 1
            batch_len += 1
        if batch_len == 0:
            batch_len = 1

    # Enforce minimum batch gain unless forced, near the hard limit, or freeing substantial tokens.
    if not force and batch_len < thresholds.min_batch_turns:
        freed_tokens = sum(per_turn_tokens[:batch_len])
        near_hard_limit = active_tokens >= int(thresholds.hard_limit_tokens * 0.85)
        meaningful_token_gain = over_tokens and freed_tokens >= max(200, int(thresholds.trigger_tokens * 0.20))
        if not (near_hard_limit or meaningful_token_gain):
            return BatchCompactionPlan(
                should_compact=False,
                reason="below_min_batch_gain",
                thresholds=thresholds,
                active_history_tokens=active_tokens,
                eligible_turn_count=len(eligible),
                blocked_by_unfinished_turn_index=blocked_turn_idx,
                turns_to_compact=(),
                preserved_turns=tuple(eligible),
            )

    reason = (
        "manual"
        if force
        else ("token_watermark" if over_tokens else "turn_watermark")
    )
    return BatchCompactionPlan(
        should_compact=True,
        reason=reason,
        thresholds=thresholds,
        active_history_tokens=active_tokens,
        eligible_turn_count=len(eligible),
        blocked_by_unfinished_turn_index=blocked_turn_idx,
        turns_to_compact=tuple(eligible[:batch_len]),
        preserved_turns=tuple(eligible[batch_len:]),
    )


__all__ = [
    "BatchCompactionPlan",
    "SMALL_CONTEXT_WINDOW_THRESHOLD",
    "VALID_WORKLOAD_PROFILES",
    "WatermarkThresholds",
    "contiguous_completed_prefix",
    "normalize_workload_profile",
    "resolve_watermark_thresholds",
    "select_compaction_batch",
]
