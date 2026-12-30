"""Out-of-band context manifest, prefix-divergence tracking, and cache cost telemetry.

This module keeps all diagnostic and prompt-cache accounting metadata strictly
out-of-band (structured logs, turn telemetry metadata, and context lifecycle
records) so no diagnostic labels or digests are ever embedded into cached prompt
prefixes and no private user content or raw person identifiers are logged.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import importlib.util
import json
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Literal, Optional
import weakref

from strands.models.model import CacheConfig

from custom_agents._ports import TURN_CONTEXT_PORT
from custom_agents.prompt_caching import (
    PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY,
    build_cache_config,
    clone_model_with_cache_config,
    compute_prompt_cache_key,
    is_upkeep_agent_type,
    pop_warm_compaction_prefix,
    prompt_caching_policy_from_mapping,
    record_warm_compaction_prefix,
    resolve_cache_ttl,
    stream_with_ttl_fallback,
    sync_learned_model_state,
)
from runtime_settings.runtime_paths import agent_layout
from ua_kernel.atomic_io import sha256_bytes
from ua_kernel.model_request_options import (
    LITELLM_API_MODE_CHAT_COMPLETIONS,
    normalize_litellm_api_mode,
    normalize_model_provider,
)

logger = logging.getLogger(__name__)

PROMPT_CACHE_TURN_CONTEXT_KEY = "prompt_cache_turn_context"
PROMPT_CACHE_CHECKS_STATE_KEY = "prompt_cache_checks"
PROMPT_CACHE_MESSAGE_MEMO_KEY = "_prompt_cache_message_digest_memo"

HISTORY_SECTION_NAMES: frozenset[str] = frozenset(
    {
        "conversation_history",
        "execution_digest",
        "task_history",
        "task_clarifications",
        "earlier_turn_work",
    }
)

DivergencePoint = Literal["none", "model", "tools", "system", "messages"]

_DEFAULT_MAX_TRACKED_SCOPES = 256
_TRACKERS_LOCK = threading.Lock()
_AGENT_TRACKERS: "weakref.WeakKeyDictionary[Any, PrefixDivergenceTracker]" = (
    weakref.WeakKeyDictionary()
)
_REGISTERED_STRANDS_LOCK = threading.Lock()
_REGISTERED_STRANDS_AGENTS: "weakref.WeakSet[Any]" = weakref.WeakSet()
_MIDDLEWARE_LANE_SEQ = 0
_OFFLINE_MODEL_COST_LOCK = threading.Lock()
_OFFLINE_MODEL_COST_MAP: Optional[dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Shared canonical digest helpers (reused by context_debug_dump)
# ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    """Return the full lowercase hex SHA-256 digest of a UTF-8 string."""

    return sha256_bytes(str(text or "").encode("utf-8"))


def _canonicalize_for_digest(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        return {"__bytes__": len(raw), "sha256": sha256_bytes(raw)}
    if isinstance(value, Mapping):
        return {str(key): _canonicalize_for_digest(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_digest(child) for child in value]
    if hasattr(value, "model_dump"):
        try:
            return _canonicalize_for_digest(value.model_dump(mode="json"))
        except (TypeError, ValueError, AttributeError) as exc:
            logger.debug("Falling back to repr for digest canonicalization: %s", exc)
    return repr(value)


def sha256_canonical_json(value: Any) -> str:
    """Return the full lowercase hex SHA-256 digest of a canonically serialized value."""

    encoded = json.dumps(
        _canonicalize_for_digest(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return sha256_bytes(encoded.encode("utf-8"))


def short_digest(full_hex: str, *, length: int = 16) -> str:
    """Return a fixed-length prefix of a hex SHA-256 digest."""

    return str(full_hex or "")[: max(1, int(length))]


def _fast_values_equal(left: Any, right: Any) -> bool:
    """Fast structural identity check that avoids scanning unchanged strings or bytes.

    Strands deep-copies ``agent.messages`` before entering ``InvokeModelStage``,
    which preserves ``str`` and ``bytes`` object identity for unchanged blocks.
    Returning ``False`` merely triggers normal hashing; returning ``True``
    guarantees exact content equality without re-reading large strings.
    """

    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, (str, bytes, bytearray)):
        # Require pointer identity for large strings/bytes so memo lookup stays O(1).
        return False
    if isinstance(left, (int, float, bool)) or left is None:
        return bool(left == right)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _fast_values_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict):
        return len(left) == len(right) and all(
            key in right and _fast_values_equal(value, right[key])
            for key, value in left.items()
        )
    return False


@dataclass(frozen=True)
class _MemoizedMessageDigest:
    message: Any
    digest: str
    block_digests: tuple[str, ...]


def digest_messages_memoized(
    messages: Sequence[Any],
    memo: Sequence[_MemoizedMessageDigest] | None = None,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...], list[_MemoizedMessageDigest]]:
    """Digest ``messages`` while reusing digests for unchanged prefix entries in O(new messages)."""

    prior_memo = list(memo or ())
    new_memo: list[_MemoizedMessageDigest] = []
    msg_digests: list[str] = []
    block_digests_all: list[tuple[str, ...]] = []

    for index, message in enumerate(messages):
        if index < len(prior_memo) and _fast_values_equal(message, prior_memo[index].message):
            reused = prior_memo[index]
            new_memo.append(reused)
            msg_digests.append(reused.digest)
            block_digests_all.append(reused.block_digests)
            continue

        if isinstance(message, Mapping):
            raw_content = message.get("content")
            if isinstance(raw_content, (list, tuple)):
                block_digests = tuple(
                    short_digest(sha256_canonical_json(block)) for block in raw_content
                )
            elif raw_content is not None:
                block_digests = (short_digest(sha256_canonical_json(raw_content)),)
            else:
                block_digests = ()
            # Exclude Strands SDK's internal per-invocation message tracking_id (never sent on the wire).
            extra_keys = {
                str(key): value
                for key, value in message.items()
                if key not in ("role", "content", "tracking_id")
            }
            msg_digest = short_digest(
                sha256_canonical_json(
                    {
                        "role": message.get("role"),
                        "blocks": block_digests,
                        **({"extra": extra_keys} if extra_keys else {}),
                    }
                )
            )
        else:
            msg_digest = short_digest(sha256_canonical_json(message))
            block_digests = (msg_digest,)

        entry = _MemoizedMessageDigest(
            message=message,
            digest=msg_digest,
            block_digests=block_digests,
        )
        new_memo.append(entry)
        msg_digests.append(msg_digest)
        block_digests_all.append(block_digests)

    return tuple(msg_digests), tuple(block_digests_all), new_memo


# ---------------------------------------------------------------------------
# Out-of-band Context Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextManifest:
    """Privacy-safe per-turn summary of context assembly layers and counts."""

    assembly_token: str
    context_epoch_id: Optional[str]
    recovery_attempt: int
    estimated_total_tokens: int
    max_context_tokens: Optional[int]
    soft_limit_tokens: Optional[int]
    hard_limit_tokens: Optional[int]
    layer_tokens: dict[str, int]
    stable_block_tokens: int
    dynamic_block_tokens: int
    included_sections: tuple[str, ...]
    included_count: int
    omitted_count: int
    degraded_sections: tuple[str, ...]
    degraded_count: int
    offloaded_count: int = 0
    interaction_class: str = "human_lead"
    domain_profile: str = "chat"
    disable_cache_for_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "assembly_token": self.assembly_token,
            "context_epoch_id": self.context_epoch_id,
            "recovery_attempt": self.recovery_attempt,
            "estimated_total_tokens": self.estimated_total_tokens,
            "max_context_tokens": self.max_context_tokens,
            "soft_limit_tokens": self.soft_limit_tokens,
            "hard_limit_tokens": self.hard_limit_tokens,
            "layer_tokens": dict(self.layer_tokens),
            "stable_block_tokens": self.stable_block_tokens,
            "dynamic_block_tokens": self.dynamic_block_tokens,
            "included_sections": list(self.included_sections),
            "included_count": self.included_count,
            "omitted_count": self.omitted_count,
            "degraded_sections": list(self.degraded_sections),
            "degraded_count": self.degraded_count,
            "offloaded_count": self.offloaded_count,
            "interaction_class": self.interaction_class,
            "domain_profile": self.domain_profile,
            "disable_cache_for_run": self.disable_cache_for_run,
        }


def build_context_manifest(
    *,
    assembly_token: str,
    context_epoch_id: Optional[str],
    recovery_attempt: int,
    sections: Sequence[Any],
    estimated_total_tokens: int,
    max_context_tokens: Optional[int],
    soft_limit_tokens: Optional[int],
    hard_limit_tokens: Optional[int],
    stable_block_tokens: int,
    dynamic_block_tokens: int,
    omitted_count: int = 0,
    degraded_sections: Sequence[str] = (),
    offloaded_count: int = 0,
    interaction_class: str = "human_lead",
    domain_profile: str = "chat",
    disable_cache_for_run: bool = False,
) -> ContextManifest:
    """Build a privacy-safe ``ContextManifest`` from assembled sections."""

    layer_tokens = {
        "agent_static": 0,
        "stable_context": 0,
        "history": 0,
        "dynamic_tail": 0,
    }
    included_names: list[str] = []
    for section in sections:
        name = str(getattr(section, "name", "") or "")
        tokens = max(0, int(getattr(section, "estimated_tokens", 0) or 0))
        priority = int(getattr(section, "priority", 0) or 0)
        volatility = str(getattr(section, "volatility", "turn") or "turn")
        if name:
            included_names.append(name)
        if name == "system_prompt" or priority == 0:
            layer_tokens["agent_static"] += tokens
        elif name in HISTORY_SECTION_NAMES:
            layer_tokens["history"] += tokens
        elif volatility == "stable":
            layer_tokens["stable_context"] += tokens
        else:
            layer_tokens["dynamic_tail"] += tokens

    normalized_degraded = tuple(sorted({str(name) for name in degraded_sections if str(name)}))
    return ContextManifest(
        assembly_token=str(assembly_token or ""),
        context_epoch_id=context_epoch_id,
        recovery_attempt=max(0, int(recovery_attempt or 0)),
        estimated_total_tokens=max(0, int(estimated_total_tokens or 0)),
        max_context_tokens=max_context_tokens,
        soft_limit_tokens=soft_limit_tokens,
        hard_limit_tokens=hard_limit_tokens,
        layer_tokens=layer_tokens,
        stable_block_tokens=max(0, int(stable_block_tokens or 0)),
        dynamic_block_tokens=max(0, int(dynamic_block_tokens or 0)),
        included_sections=tuple(included_names),
        included_count=len(included_names),
        omitted_count=max(0, int(omitted_count or 0)),
        degraded_sections=normalized_degraded,
        degraded_count=len(normalized_degraded),
        offloaded_count=max(0, int(offloaded_count or 0)),
        interaction_class=str(interaction_class or "human_lead"),
        domain_profile=str(domain_profile or "chat"),
        disable_cache_for_run=bool(disable_cache_for_run),
    )


def update_context_manifest_offloaded(
    manifest: ContextManifest,
    *,
    offloaded_count: int,
) -> ContextManifest:
    """Return a copy of ``manifest`` with an updated ``offloaded_count``."""

    return replace(manifest, offloaded_count=max(0, int(offloaded_count or 0)))


def count_offloaded_tool_events(
    invocation_state: Optional[Mapping[str, Any]] = None,
) -> int:
    """Count tool-result offloads recorded in ``invocation_state['request_state']``."""

    if not isinstance(invocation_state, Mapping):
        return 0
    request_state = invocation_state.get("request_state")
    if not isinstance(request_state, Mapping):
        return 0
    events = request_state.get("tool_result_budget_events")
    if not isinstance(events, list):
        return 0
    return len(events)


def log_context_manifest(
    manifest: ContextManifest,
    *,
    agent_id: str,
    logger_: Optional[logging.Logger] = None,
) -> None:
    """Emit the out-of-band ``event=context_manifest`` structured log (no private content)."""

    log = logger_ or logger
    layers = manifest.layer_tokens
    log.info(
        "[%s] Context manifest recorded: event=context_manifest assembly_token=%s "
        "context_epoch_id=%s recovery_attempt=%s interaction_class=%s domain_profile=%s "
        "disable_cache_for_run=%s estimated_total_tokens=%s "
        "max_context_tokens=%s soft_limit_tokens=%s hard_limit_tokens=%s "
        "agent_static=%s stable_context=%s history=%s "
        "dynamic_tail=%s stable_block_tokens=%s dynamic_block_tokens=%s "
        "included_count=%s omitted_count=%s degraded_count=%s offloaded_count=%s",
        agent_id,
        manifest.assembly_token or "-",
        manifest.context_epoch_id or "-",
        manifest.recovery_attempt,
        manifest.interaction_class,
        manifest.domain_profile,
        manifest.disable_cache_for_run,
        manifest.estimated_total_tokens,
        manifest.max_context_tokens,
        manifest.soft_limit_tokens,
        manifest.hard_limit_tokens,
        layers.get("agent_static", 0),
        layers.get("stable_context", 0),
        layers.get("history", 0),
        layers.get("dynamic_tail", 0),
        manifest.stable_block_tokens,
        manifest.dynamic_block_tokens,
        manifest.included_count,
        manifest.omitted_count,
        manifest.degraded_count,
        manifest.offloaded_count,
    )


# ---------------------------------------------------------------------------
# Prefix-divergence tracker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefixSnapshot:
    """Compact digest snapshot of one model call's cacheable request prefix."""

    model_digest: str
    tools_digest: str
    system_digest: str
    message_digests: tuple[str, ...]
    message_block_digests: tuple[tuple[str, ...], ...]
    tool_count: int
    message_count: int
    cached_last_message_prefix_blocks: Optional[int] = None
    turn_id: Optional[str] = None
    is_tool_continuation: bool = False


@dataclass(frozen=True)
class PrefixDivergenceResult:
    """Comparison of a model call's prefix against the previous call in the same scope."""

    diverged_at: DivergencePoint
    first_call: bool
    diverged_message_index: Optional[int]
    diverged_block_index: Optional[int]
    matched_message_prefix_count: int
    prior_message_count: int
    current_message_count: int
    model_digest: str
    tools_digest: str
    system_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "diverged_at": self.diverged_at,
            "first_call": self.first_call,
            "diverged_message_index": self.diverged_message_index,
            "diverged_block_index": self.diverged_block_index,
            "matched_message_prefix_count": self.matched_message_prefix_count,
            "prior_message_count": self.prior_message_count,
            "current_message_count": self.current_message_count,
            "model_digest": self.model_digest,
            "tools_digest": self.tools_digest,
            "system_digest": self.system_digest,
        }


class PrefixDivergenceTracker:
    """Thread-safe bounded tracker classifying prefix divergence per scope and lane."""

    def __init__(self, *, max_scopes: int = _DEFAULT_MAX_TRACKED_SCOPES) -> None:
        self._max_scopes = max(1, int(max_scopes))
        self._lock = threading.Lock()
        # Maps scope_key -> (last_call_snapshot, turn_base_snapshot).
        # Within a turn, calls compare strictly against last_call_snapshot; across turns,
        # the next turn compares against the previous turn's initial turn_base_snapshot
        # so ephemeral inner-loop tool messages do not trigger false-positive breaks.
        self._snapshots: OrderedDict[str | tuple[str, str], tuple[PrefixSnapshot, PrefixSnapshot]] = OrderedDict()

    def record_and_compare(
        self,
        scope_key: str | tuple[str, str],
        snapshot: PrefixSnapshot,
    ) -> PrefixDivergenceResult:
        with self._lock:
            prior_pair = self._snapshots.get(scope_key)
            if prior_pair is None:
                prior: Optional[PrefixSnapshot] = None
                allow_cached_prefix_on_last = False
                self._snapshots[scope_key] = (snapshot, snapshot)
            else:
                prior_last, prior_turn_base = prior_pair
                if snapshot.turn_id is not None and prior_last.turn_id is not None:
                    if snapshot.turn_id != prior_last.turn_id:
                        prior = prior_turn_base
                        allow_cached_prefix_on_last = True
                        self._snapshots[scope_key] = (snapshot, snapshot)
                    elif snapshot.is_tool_continuation or len(snapshot.message_digests) > len(prior_last.message_digests):
                        prior = prior_last
                        allow_cached_prefix_on_last = False
                        self._snapshots[scope_key] = (snapshot, prior_turn_base)
                    else:
                        prior = prior_turn_base
                        allow_cached_prefix_on_last = True
                        self._snapshots[scope_key] = (snapshot, snapshot)
                elif snapshot.is_tool_continuation:
                    prior = prior_last
                    allow_cached_prefix_on_last = False
                    self._snapshots[scope_key] = (snapshot, prior_turn_base)
                elif prior_last.is_tool_continuation:
                    prior = prior_turn_base
                    allow_cached_prefix_on_last = True
                    self._snapshots[scope_key] = (snapshot, snapshot)
                else:
                    prior = prior_last
                    allow_cached_prefix_on_last = True
                    self._snapshots[scope_key] = (snapshot, snapshot)
            self._snapshots.move_to_end(scope_key)
            while len(self._snapshots) > self._max_scopes:
                self._snapshots.popitem(last=False)

        if prior is None:
            return PrefixDivergenceResult(
                diverged_at="none",
                first_call=True,
                diverged_message_index=None,
                diverged_block_index=None,
                matched_message_prefix_count=0,
                prior_message_count=0,
                current_message_count=snapshot.message_count,
                model_digest=snapshot.model_digest,
                tools_digest=snapshot.tools_digest,
                system_digest=snapshot.system_digest,
            )

        if prior.model_digest != snapshot.model_digest:
            return self._divergence(prior, snapshot, diverged_at="model")
        if prior.tools_digest != snapshot.tools_digest:
            return self._divergence(prior, snapshot, diverged_at="tools")
        if prior.system_digest != snapshot.system_digest:
            return self._divergence(prior, snapshot, diverged_at="system")

        shared_len = min(len(prior.message_digests), len(snapshot.message_digests))
        prior_last_idx = len(prior.message_digests) - 1
        for msg_idx in range(shared_len):
            if prior.message_digests[msg_idx] != snapshot.message_digests[msg_idx]:
                prior_blocks = prior.message_block_digests[msg_idx]
                curr_blocks = snapshot.message_block_digests[msg_idx]
                # Across turns (or on fresh turn resets), only the cached prefix blocks of
                # the prior turn's prompt message must match; within a turn, comparison stays strict.
                if (
                    allow_cached_prefix_on_last
                    and msg_idx == prior_last_idx
                    and prior.cached_last_message_prefix_blocks is not None
                    and prior.cached_last_message_prefix_blocks > 0
                ):
                    prefix_k = prior.cached_last_message_prefix_blocks
                    if len(curr_blocks) >= prefix_k and curr_blocks[:prefix_k] == prior_blocks[:prefix_k]:
                        continue
                block_idx = _first_differing_index(prior_blocks, curr_blocks)
                return self._divergence(
                    prior,
                    snapshot,
                    diverged_at="messages",
                    diverged_message_index=msg_idx,
                    diverged_block_index=block_idx,
                    matched_message_prefix_count=msg_idx,
                )

        if len(snapshot.message_digests) < len(prior.message_digests):
            return self._divergence(
                prior,
                snapshot,
                diverged_at="messages",
                diverged_message_index=len(snapshot.message_digests),
                diverged_block_index=0,
                matched_message_prefix_count=len(snapshot.message_digests),
            )

        return self._divergence(
            prior,
            snapshot,
            diverged_at="none",
            matched_message_prefix_count=len(prior.message_digests),
        )

    def clear(self) -> None:
        with self._lock:
            self._snapshots.clear()

    @staticmethod
    def _divergence(
        prior: PrefixSnapshot,
        snapshot: PrefixSnapshot,
        *,
        diverged_at: DivergencePoint,
        diverged_message_index: Optional[int] = None,
        diverged_block_index: Optional[int] = None,
        matched_message_prefix_count: int = 0,
    ) -> PrefixDivergenceResult:
        return PrefixDivergenceResult(
            diverged_at=diverged_at,
            first_call=False,
            diverged_message_index=diverged_message_index,
            diverged_block_index=diverged_block_index,
            matched_message_prefix_count=matched_message_prefix_count,
            prior_message_count=prior.message_count,
            current_message_count=snapshot.message_count,
            model_digest=snapshot.model_digest,
            tools_digest=snapshot.tools_digest,
            system_digest=snapshot.system_digest,
        )


def _first_differing_index(left: Sequence[str], right: Sequence[str]) -> int:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    return limit


def tracker_for_agent(agent: Any) -> PrefixDivergenceTracker:
    """Return a stable ``PrefixDivergenceTracker`` associated with ``agent`` across rebuilds."""

    if agent is None:
        return PrefixDivergenceTracker()
    with _TRACKERS_LOCK:
        try:
            existing = _AGENT_TRACKERS.get(agent)
            if existing is None:
                existing = PrefixDivergenceTracker()
                _AGENT_TRACKERS[agent] = existing
            return existing
        except TypeError:
            return PrefixDivergenceTracker()


def _system_prompt_text_for_key(system_prompt: Any) -> str:
    if system_prompt is None:
        return ""
    if isinstance(system_prompt, str):
        return system_prompt
    return json.dumps(
        _canonicalize_for_digest(system_prompt),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def _latest_user_is_tool_result(messages: Sequence[Any]) -> bool:
    for message in reversed(messages):
        if isinstance(message, Mapping) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, Sequence):
                return any(
                    isinstance(block, Mapping) and "toolResult" in block
                    for block in content
                )
            return False
    return False


def _build_prefix_snapshot(
    *,
    provider: str,
    model_id: str,
    litellm_api_mode: str,
    reasoning_effort: Optional[str],
    tool_specs: Sequence[Any] | None,
    system_prompt: Any,
    messages: Sequence[Any],
    invocation_state: dict[str, Any],
    effective_trailing_blocks: int = 0,
    turn_id: Optional[str] = None,
) -> PrefixSnapshot:
    model_digest = short_digest(
        sha256_canonical_json(
            {
                "provider": provider,
                "model_id": model_id,
                "litellm_api_mode": litellm_api_mode,
                "reasoning_effort": reasoning_effort,
            }
        )
    )
    tool_list = list(tool_specs or ())
    tools_digest = short_digest(sha256_canonical_json(tool_list))
    system_digest = short_digest(sha256_canonical_json(system_prompt))
    prior_memo = invocation_state.get(PROMPT_CACHE_MESSAGE_MEMO_KEY)
    msg_digests, block_digests, new_memo = digest_messages_memoized(
        messages,
        prior_memo if isinstance(prior_memo, list) else None,
    )
    invocation_state[PROMPT_CACHE_MESSAGE_MEMO_KEY] = new_memo
    cached_last_prefix: Optional[int] = None
    if effective_trailing_blocks > 0 and block_digests:
        last_block_count = len(block_digests[-1])
        if last_block_count > effective_trailing_blocks:
            cached_last_prefix = last_block_count - effective_trailing_blocks
    return PrefixSnapshot(
        model_digest=model_digest,
        tools_digest=tools_digest,
        system_digest=system_digest,
        message_digests=msg_digests,
        message_block_digests=block_digests,
        tool_count=len(tool_list),
        message_count=len(messages),
        cached_last_message_prefix_blocks=cached_last_prefix,
        turn_id=turn_id,
        is_tool_continuation=_latest_user_is_tool_result(messages),
    )


# ---------------------------------------------------------------------------
# Per-call trailing-block boundary placement & middleware
# ---------------------------------------------------------------------------


def effective_dynamic_trailing_blocks(
    messages: Sequence[Any],
    *,
    configured_trailing_blocks: int,
    stable_prompt: str = "",
) -> int:
    """Return ``configured_trailing_blocks`` only while the latest user message is the turn prompt.

    Once an inner-loop ``toolResult`` user message follows the initial prompt,
    returns ``0`` so Strands places the managed conversation cache point at the
    end of the tool-result message instead of dropping or misplacing it.
    """

    trailing = int(configured_trailing_blocks or 0)
    if trailing <= 0 or not messages:
        return 0
    latest_user: Optional[Mapping[str, Any]] = None
    for message in reversed(messages):
        if isinstance(message, Mapping) and message.get("role") == "user":
            latest_user = message
            break
    if latest_user is None:
        return 0
    content = latest_user.get("content")
    if not isinstance(content, list) or len(content) <= trailing:
        return 0
    if any(isinstance(block, Mapping) and "toolResult" in block for block in content):
        return 0
    if stable_prompt:
        first_block = content[0]
        if (
            not isinstance(first_block, Mapping)
            or len(first_block) != 1
            or first_block.get("text") != stable_prompt
        ):
            return 0
    return trailing


def _resolve_tracker_lane_key(
    agent: Any,
    strands_agent: Any,
    turn_map: Mapping[str, Any],
    work: Any,
    *,
    fallback_lane_id: str,
) -> str:
    """Resolve an internal per-lane key so concurrent lanes for one person never collide.

    This key is only used inside ``PrefixDivergenceTracker`` and is never added
    to the provider cache key or emitted in logs.
    """

    explicit_lane = str(turn_map.get("lane_key") or "").strip()
    if explicit_lane:
        return explicit_lane

    main_runtime = getattr(agent, "strands_runtime", None)
    main_strands = getattr(main_runtime, "strands_agent", None)
    is_main_lane = main_strands is not None and strands_agent is main_strands

    conversation_id = str(turn_map.get("conversation_id") or "").strip()
    if is_main_lane:
        return f"conv:{conversation_id}" if conversation_id else "main"

    root_task_id = str(
        getattr(work, "request_task_id", None)
        or turn_map.get("top_level_task_id")
        or getattr(work, "task_id", None)
        or turn_map.get("task_id")
        or ""
    ).strip()
    if root_task_id:
        return f"task:{root_task_id}"
    return fallback_lane_id


def _resolve_call_runtime_fields(
    agent: Any,
    context: Any,
    invocation_state: Mapping[str, Any],
    *,
    strands_agent: Any = None,
    fallback_lane_id: str = "main",
) -> dict[str, Any]:
    turn_ctx = invocation_state.get(PROMPT_CACHE_TURN_CONTEXT_KEY)
    turn_map: Mapping[str, Any] = turn_ctx if isinstance(turn_ctx, Mapping) else {}
    raw_work = (
        TURN_CONTEXT_PORT.require().current_task_work()
        if TURN_CONTEXT_PORT.is_bound()
        else None
    )
    work = (
        raw_work
        if (raw_work is not None and not getattr(raw_work, "handling_finished", False))
        else None
    )
    person_bundle = getattr(work, "person_model", None) if work is not None else None
    person_profile = getattr(person_bundle, "profile", None) if person_bundle is not None else None

    model_cfg = getattr(context.model, "config", None)
    model_cfg_map: Mapping[str, Any] = model_cfg if isinstance(model_cfg, Mapping) else {}

    provider = str(
        getattr(person_bundle, "provider", None)
        or turn_map.get("provider")
        or getattr(agent, "model_provider", None)
        or "openai"
    )
    model_id = str(
        getattr(person_profile, "model_id", None)
        or model_cfg_map.get("model_id")
        or turn_map.get("model_id")
        or getattr(agent, "model_id", None)
        or ""
    )
    litellm_api_mode = normalize_litellm_api_mode(
        getattr(person_profile, "api_mode", None)
        or turn_map.get("litellm_api_mode")
        or getattr(agent, "litellm_api_mode", None)
        or LITELLM_API_MODE_CHAT_COMPLETIONS
    )
    verified_person_id = (
        getattr(person_bundle, "person_id", None)
        or turn_map.get("verified_person_id")
    )
    named_agent_type = str(
        turn_map.get("named_agent_type")
        or getattr(agent, "named_agent_type", None)
        or ""
    )
    is_team_lead = bool(
        turn_map.get("is_team_lead")
        if "is_team_lead" in turn_map
        else getattr(agent, "is_team_lead", False)
    )
    is_scheduled = bool(turn_map.get("is_scheduled", False))
    is_background_upkeep = bool(
        turn_map.get("is_background_upkeep")
        if "is_background_upkeep" in turn_map
        else is_upkeep_agent_type(named_agent_type)
    )
    is_one_shot = bool(turn_map.get("is_one_shot", False))
    reasoning_effort = (
        None
        if person_bundle is not None
        else (turn_map.get("reasoning_effort") or getattr(agent, "reasoning_effort", None))
    )
    team_id = str(turn_map.get("team_id") or getattr(agent, "team_id", None) or "")
    stable_prompt = str(turn_map.get("stable_prompt") or "")
    stable_first_block = str(turn_map.get("stable_first_block") or stable_prompt or "")
    layer2_system_block = str(turn_map.get("layer2_system_block") or "")
    policy = prompt_caching_policy_from_mapping(getattr(agent, "prompt_caching", None))

    layout = None
    if getattr(agent, "instance_root", None) or getattr(agent, "workspace_dir", None):
        try:
            layout = agent_layout(agent)
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("Could not resolve agent layout for prompt cache key: %s", exc)

    lane_key = _resolve_tracker_lane_key(
        agent,
        strands_agent,
        turn_map,
        work,
        fallback_lane_id=fallback_lane_id,
    )

    task_id = str(
        turn_map.get("task_id")
        or getattr(work, "task_id", None)
        or ""
    ).strip() or None

    return {
        "provider": normalize_model_provider(provider),
        "model_id": model_id,
        "litellm_api_mode": litellm_api_mode,
        "verified_person_id": verified_person_id,
        "named_agent_type": named_agent_type,
        "is_team_lead": is_team_lead,
        "is_scheduled": is_scheduled,
        "is_background_upkeep": is_background_upkeep,
        "is_one_shot": is_one_shot,
        "reasoning_effort": reasoning_effort,
        "team_id": team_id,
        "task_id": task_id,
        "included_task_ids": list(turn_map.get("included_task_ids") or ()),
        "layer2_snapshot_revision": turn_map.get("layer2_snapshot_revision"),
        "layer2_snapshot_sha256": turn_map.get("layer2_snapshot_sha256"),
        "stable_prompt": stable_prompt,
        "stable_first_block": stable_first_block,
        "layer2_system_block": layer2_system_block,
        "policy": policy,
        "layout": layout,
        "lane_key": lane_key,
    }


def _append_layer2_system_block(system_prompt: Any, layer2_system_block: str) -> Any:
    """Return a per-call system prompt with frozen Layer 2 appended as a system block (never mutating shared state)."""

    layer2_text = str(layer2_system_block or "").strip()
    if not layer2_text:
        return system_prompt
    blocks: list[dict[str, Any]] = []
    if isinstance(system_prompt, str):
        if system_prompt:
            blocks.append({"text": system_prompt})
    elif isinstance(system_prompt, Sequence):
        for item in system_prompt:
            if isinstance(item, Mapping):
                blocks.append(dict(item))
            elif item is not None:
                blocks.append({"text": str(item)})
    elif system_prompt is not None:
        blocks.append({"text": str(system_prompt)})
    # Idempotent guard against duplicate injection if middleware is called on an already-augmented context.
    if not any(block.get("text") == layer2_text for block in blocks):
        blocks.append({"text": layer2_text})
    return blocks


def is_prompt_cache_middleware_registered(strands_agent: Any) -> bool:
    """Return True iff the InvokeModelStage Layer-2 / prompt-cache middleware is registered on ``strands_agent``."""

    return _is_middleware_registered(strands_agent)


def _next_middleware_lane_id() -> str:
    global _MIDDLEWARE_LANE_SEQ
    with _REGISTERED_STRANDS_LOCK:
        _MIDDLEWARE_LANE_SEQ += 1
        return f"strands:{_MIDDLEWARE_LANE_SEQ}"


def _is_middleware_registered(strands_agent: Any) -> bool:
    with _REGISTERED_STRANDS_LOCK:
        try:
            return strands_agent in _REGISTERED_STRANDS_AGENTS
        except TypeError:
            return False


def _mark_middleware_registered(strands_agent: Any) -> None:
    with _REGISTERED_STRANDS_LOCK:
        try:
            _REGISTERED_STRANDS_AGENTS.add(strands_agent)
        except TypeError:
            logger.debug("Could not weakly track middleware registration on %s", type(strands_agent).__name__)


def register_prompt_cache_middleware(
    strands_agent: Any,
    *,
    agent: Any,
    tracker: Optional[PrefixDivergenceTracker] = None,
    scope_secret: bytes | None = None,
    logger_: Optional[logging.Logger] = None,
    required: bool = False,
) -> bool:
    """Register per-call Layer-2 system delivery, prompt-caching, and prefix-divergence middleware."""

    log = logger_ or logger
    if _is_middleware_registered(strands_agent):
        return True
    try:
        from strands.middleware import InvokeModelStage

        add_middleware = strands_agent.add_middleware
    except (AttributeError, ImportError) as exc:
        if required:
            raise RuntimeError(
                f"Required Layer-2 / prompt-cache middleware unavailable on Strands agent: {exc}"
            ) from exc
        log.warning(
            "Prompt-cache middleware unavailable on Strands agent; continuing without it: %s",
            exc,
        )
        return False

    active_tracker = tracker if tracker is not None else tracker_for_agent(agent)
    fallback_lane_id = _next_middleware_lane_id()

    async def prompt_cache_middleware(
        context: Any,
        next_fn: Callable[[Any], AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        invocation_state = (
            context.invocation_state
            if isinstance(getattr(context, "invocation_state", None), dict)
            else {}
        )
        fields = _resolve_call_runtime_fields(
            agent,
            context,
            invocation_state,
            strands_agent=strands_agent,
            fallback_lane_id=fallback_lane_id,
        )
        provider: str = fields["provider"]
        model_id: str = fields["model_id"]
        litellm_api_mode: str = fields["litellm_api_mode"]
        policy = fields["policy"]
        effective_system_prompt = _append_layer2_system_block(
            context.system_prompt,
            fields["layer2_system_block"],
        )

        configured_trailing = int(
            invocation_state.get(PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY) or 0
        )
        trailing_blocks = effective_dynamic_trailing_blocks(
            context.messages,
            configured_trailing_blocks=configured_trailing,
            stable_prompt=fields["stable_first_block"],
        )
        incoming_trailing = max(
            0, int(getattr(context, "dynamic_trailing_blocks", 0) or 0)
        )
        effective_trailing_blocks = max(incoming_trailing, trailing_blocks)

        cache_key = compute_prompt_cache_key(
            team_id=fields["team_id"],
            verified_person_id=fields["verified_person_id"],
            agent_type=fields["named_agent_type"],
            model_id=model_id,
            tool_specs=context.tool_specs,
            system_prompt=_system_prompt_text_for_key(effective_system_prompt),
            layout=fields["layout"],
            scope_secret=scope_secret,
        )
        key_parts = cache_key.split("-", 2)
        scope_hash = key_parts[1] if len(key_parts) >= 2 else cache_key

        snapshot = _build_prefix_snapshot(
            provider=provider,
            model_id=model_id,
            litellm_api_mode=litellm_api_mode,
            reasoning_effort=fields["reasoning_effort"],
            tool_specs=context.tool_specs,
            system_prompt=effective_system_prompt,
            messages=context.messages,
            invocation_state=invocation_state,
            effective_trailing_blocks=effective_trailing_blocks,
            turn_id=fields["task_id"],
        )
        divergence = active_tracker.record_and_compare(
            (scope_hash, fields["lane_key"]),
            snapshot,
        )

        ttl = resolve_cache_ttl(
            policy,
            is_team_lead=fields["is_team_lead"],
            is_scheduled=fields["is_scheduled"],
            is_background_upkeep=fields["is_background_upkeep"],
            is_one_shot=fields["is_one_shot"],
            provider=provider,
            model_id=model_id,
        )
        cache_config = build_cache_config(
            provider=provider,
            model_id=model_id,
            litellm_api_mode=litellm_api_mode,
            policy=policy,
            ttl=ttl,
            cache_key=cache_key,
            disable_caching=fields["is_one_shot"],
            model=context.model,
        )

        check_summary = {
            **divergence.to_dict(),
            "scope_hash": scope_hash,
            "tool_count": snapshot.tool_count,
            "message_count": snapshot.message_count,
            "cache_enabled": cache_config is not None,
            "cache_ttl": cache_config.ttl if cache_config is not None else None,
            "dynamic_trailing_blocks": effective_trailing_blocks,
            "stable_boundary_applied": trailing_blocks > 0 or bool(fields["layer2_system_block"]),
            "layer2_in_system_prompt": bool(fields["layer2_system_block"]),
        }
        request_state = invocation_state.setdefault("request_state", {})
        if isinstance(request_state, dict):
            request_state.setdefault(PROMPT_CACHE_CHECKS_STATE_KEY, []).append(check_summary)

        log.info(
            "[%s] Prompt cache prefix check: event=prompt_cache_prefix_check "
            "scope_hash=%s diverged_at=%s first_call=%s diverged_message_index=%s "
            "diverged_block_index=%s matched_message_prefix_count=%s message_count=%s "
            "tool_count=%s model_digest=%s tools_digest=%s system_digest=%s "
            "cache_enabled=%s cache_ttl=%s dynamic_trailing_blocks=%s",
            getattr(agent, "id", "agent"),
            scope_hash,
            divergence.diverged_at,
            divergence.first_call,
            divergence.diverged_message_index,
            divergence.diverged_block_index,
            divergence.matched_message_prefix_count,
            snapshot.message_count,
            snapshot.tool_count,
            snapshot.model_digest,
            snapshot.tools_digest,
            snapshot.system_digest,
            cache_config is not None,
            cache_config.ttl if cache_config is not None else None,
            effective_trailing_blocks,
        )

        base_model = context.model
        can_record_warm_prefix = bool(
            not fields["is_one_shot"]
            and not fields["is_background_upkeep"]
            and fields["task_id"]
            and effective_system_prompt
        )

        async def _call_stream(
            active_cfg: Optional[CacheConfig],
        ) -> AsyncGenerator[Any, None]:
            check_summary["cache_ttl"] = (
                active_cfg.ttl if active_cfg is not None else None
            )
            scoped_model = clone_model_with_cache_config(base_model, active_cfg)
            scoped_context = context.replace(
                model=scoped_model,
                system_prompt=effective_system_prompt,
                dynamic_trailing_blocks=effective_trailing_blocks,
            )
            recorded_for_attempt = False
            try:
                async for event in next_fn(scoped_context):
                    if not recorded_for_attempt and can_record_warm_prefix:
                        recorded_for_attempt = True
                        if active_cfg is not None:
                            record_warm_compaction_prefix(
                                task_id=str(fields["task_id"]),
                                provider=provider,
                                model_id=model_id,
                                system_prompt=effective_system_prompt,
                                cache_config=active_cfg,
                                tool_specs=context.tool_specs,
                                messages=context.messages,
                                reasoning_effort=fields["reasoning_effort"],
                                included_task_ids=fields["included_task_ids"],
                                snapshot_revision=fields.get("layer2_snapshot_revision"),
                                base_snapshot_sha256=fields.get("layer2_snapshot_sha256"),
                            )
                        else:
                            pop_warm_compaction_prefix(str(fields["task_id"]))
                    yield event
            finally:
                sync_learned_model_state(scoped_model, base_model)

        async for event in stream_with_ttl_fallback(
            _call_stream,
            provider=provider,
            model_id=model_id,
            cache_config=cache_config,
        ):
            yield event

    try:
        add_middleware(InvokeModelStage.Wrap, prompt_cache_middleware)
        _mark_middleware_registered(strands_agent)
    except Exception as exc:
        if required:
            raise RuntimeError(
                f"Required Layer-2 / prompt-cache middleware registration failed: {exc}"
            ) from exc
        log.warning(
            "Prompt-cache middleware registration failed; continuing without it: %s",
            exc,
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Offline cached vs uncached-equivalent cost telemetry
# ---------------------------------------------------------------------------


def _load_offline_model_cost_map() -> Mapping[str, Any]:
    """Return LiteLLM's offline bundled price table without network fetches or loading LiteLLM.

    Agents on other providers read the table too. ``find_spec`` only locates the
    package; ``importlib.resources.files`` would import it, which costs about
    200 MiB and two seconds in the middle of an agent's first turn.
    """

    litellm_mod = sys.modules.get("litellm")
    if litellm_mod is not None:
        loaded = getattr(litellm_mod, "model_cost", None)
        if isinstance(loaded, Mapping) and loaded:
            return loaded

    global _OFFLINE_MODEL_COST_MAP
    with _OFFLINE_MODEL_COST_LOCK:
        if _OFFLINE_MODEL_COST_MAP is not None:
            return _OFFLINE_MODEL_COST_MAP
        try:
            package = importlib.util.find_spec("litellm")
            if package is None or package.origin is None:
                raise ModuleNotFoundError("litellm is not installed")
            table = Path(package.origin).with_name("model_prices_and_context_window_backup.json")
            parsed = json.loads(table.read_text(encoding="utf-8"))
            _OFFLINE_MODEL_COST_MAP = parsed if isinstance(parsed, dict) else {}
        except (OSError, ValueError, ImportError, ModuleNotFoundError) as exc:
            logger.debug("Could not load offline LiteLLM model cost map: %s", exc)
            _OFFLINE_MODEL_COST_MAP = {}
        return _OFFLINE_MODEL_COST_MAP


def _lookup_model_pricing(
    *,
    provider: Optional[str],
    model_id: Optional[str],
    model_cost_map: Optional[Mapping[str, Any]] = None,
) -> Optional[Mapping[str, Any]]:
    raw_model = str(model_id or "").strip()
    if not raw_model:
        return None
    table = model_cost_map if model_cost_map is not None else _load_offline_model_cost_map()
    if not isinstance(table, Mapping) or not table:
        return None
    normalized_provider = (
        normalize_model_provider(provider) if str(provider or "").strip() else ""
    )
    bare_model = raw_model.split("/", 1)[-1] if "/" in raw_model else raw_model
    candidates: list[str] = []
    if normalized_provider:
        candidates.append(f"{normalized_provider}/{raw_model}")
        if bare_model != raw_model:
            candidates.append(f"{normalized_provider}/{bare_model}")
    candidates.extend([raw_model, bare_model])
    for candidate in candidates:
        entry = table.get(candidate)
        if isinstance(entry, Mapping):
            return entry
        lowered_entry = table.get(candidate.lower())
        if isinstance(lowered_entry, Mapping):
            return lowered_entry
    return None


def _opt_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0.0 else None


def _opt_nonneg_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def compute_cache_cost_telemetry(
    *,
    provider: Optional[str],
    model_id: Optional[str],
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    total_tokens: Optional[int],
    cache_read_tokens: Optional[int],
    cache_write_tokens: Optional[int],
    cache_ttl: Optional[str] = None,
    stable_block_tokens: Optional[int] = None,
    dynamic_block_tokens: Optional[int] = None,
    model_calls: Optional[int] = None,
    stable_boundary_applied: bool = False,
    model_cost_map: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compute cached vs uncached-equivalent token and USD telemetry for one turn.

    Uses Strands' numeric inclusive/exclusive check
    (``input_tokens + output_tokens == total_tokens``) rather than provider-name
    heuristics, and reads offline pricing from LiteLLM's bundled cost table so
    unknown models degrade cleanly to ``None`` USD fields with zero network I/O.
    """

    in_tok = _opt_nonneg_int(input_tokens) or 0
    out_tok = _opt_nonneg_int(output_tokens) or 0
    tot_tok = _opt_nonneg_int(total_tokens)
    cache_read = _opt_nonneg_int(cache_read_tokens) or 0
    cache_write = _opt_nonneg_int(cache_write_tokens) or 0

    has_usage = any(
        val is not None
        for val in (input_tokens, output_tokens, total_tokens, cache_read_tokens, cache_write_tokens)
    )
    if not has_usage:
        uncached_input: Optional[int] = None
        effective_input: Optional[int] = None
        cache_hit_ratio: Optional[float] = None
    else:
        if tot_tok is not None and (in_tok + out_tok) == tot_tok:
            uncached_input = max(in_tok - cache_read - cache_write, 0)
        else:
            uncached_input = in_tok
        effective_input = uncached_input + cache_read + cache_write
        cache_hit_ratio = (
            round(cache_read / effective_input, 4) if effective_input > 0 else 0.0
        )

    pricing = _lookup_model_pricing(
        provider=provider,
        model_id=model_id,
        model_cost_map=model_cost_map,
    )
    input_rate = _opt_float(pricing.get("input_cost_per_token")) if pricing else None
    output_rate = _opt_float(pricing.get("output_cost_per_token")) if pricing else None

    cached_cost_usd: Optional[float] = None
    uncached_equivalent_cost_usd: Optional[float] = None
    estimated_cache_savings_usd: Optional[float] = None

    if has_usage and input_rate is not None and output_rate is not None and uncached_input is not None and effective_input is not None:
        cache_read_rate = (
            _opt_float(pricing.get("cache_read_input_token_cost")) if pricing else None
        )
        if cache_read_rate is None:
            cache_read_rate = input_rate

        write_5m_rate = (
            _opt_float(pricing.get("cache_creation_input_token_cost")) if pricing else None
        )
        write_1h_rate = (
            _opt_float(pricing.get("cache_creation_input_token_cost_above_1hr"))
            if pricing
            else None
        )
        if cache_ttl == "1h":
            if write_1h_rate is not None:
                cache_write_rate = write_1h_rate
            elif write_5m_rate is not None:
                cache_write_rate = input_rate * 2.0
            else:
                cache_write_rate = input_rate
        else:
            cache_write_rate = write_5m_rate if write_5m_rate is not None else input_rate

        cached_cost = (
            uncached_input * input_rate
            + cache_read * cache_read_rate
            + cache_write * cache_write_rate
            + out_tok * output_rate
        )
        uncached_cost = effective_input * input_rate + out_tok * output_rate
        cached_cost_usd = round(cached_cost, 8)
        uncached_equivalent_cost_usd = round(uncached_cost, 8)
        estimated_cache_savings_usd = round(uncached_cost - cached_cost, 8)

    result: dict[str, Any] = {
        "input_tokens": _opt_nonneg_int(input_tokens),
        "output_tokens": _opt_nonneg_int(output_tokens),
        "cache_read_tokens": _opt_nonneg_int(cache_read_tokens),
        "cache_write_tokens": _opt_nonneg_int(cache_write_tokens),
        "uncached_input_tokens": uncached_input,
        "effective_input_tokens": effective_input,
        "cache_hit_ratio": cache_hit_ratio,
        "cache_ttl": cache_ttl,
        "cached_cost_usd": cached_cost_usd,
        "uncached_equivalent_cost_usd": uncached_equivalent_cost_usd,
        "estimated_cache_savings_usd": estimated_cache_savings_usd,
    }

    stable_tok = _opt_nonneg_int(stable_block_tokens)
    dynamic_tok = _opt_nonneg_int(dynamic_block_tokens)
    calls = _opt_nonneg_int(model_calls)
    if stable_tok is not None and dynamic_tok is not None:
        delta_tokens = _estimate_stable_boundary_delta_tokens(
            stable_block_tokens=stable_tok,
            dynamic_block_tokens=dynamic_tok,
            model_calls=calls or 0,
            cache_ttl=cache_ttl,
            applied=stable_boundary_applied,
        )
        delta_usd = (
            round(delta_tokens * input_rate, 8)
            if delta_tokens is not None and input_rate is not None
            else None
        )
        result["stable_boundary"] = {
            "applied": bool(stable_boundary_applied),
            "stable_block_tokens": stable_tok,
            "dynamic_block_tokens": dynamic_tok,
            "model_calls": calls,
            "cache_ttl": cache_ttl,
            "estimated_net_delta_vs_end_of_message_tokens": delta_tokens,
            "estimated_net_delta_vs_end_of_message_usd": delta_usd,
        }

    return result


def _estimate_stable_boundary_delta_tokens(
    *,
    stable_block_tokens: int,
    dynamic_block_tokens: int,
    model_calls: int,
    cache_ttl: Optional[str],
    applied: bool,
) -> Optional[float]:
    """Estimate input-token-equivalent cost delta vs end-of-message cache placement.

    Negative values indicate estimated savings; positive values indicate extra
    cost on multi-call turns where ``dynamic_block_tokens`` outweighs
    ``stable_block_tokens``.
    """

    if not applied or model_calls <= 0 or cache_ttl not in ("5m", "1h"):
        return None
    write_mult = 2.0 if cache_ttl == "1h" else 1.25
    read_mult = 0.10
    write_minus_read = write_mult - read_mult
    write_minus_base = write_mult - 1.0
    if model_calls == 1:
        delta = -(write_minus_read * stable_block_tokens) - (
            write_minus_base * dynamic_block_tokens
        )
    else:
        delta = ((1.0 - read_mult) * dynamic_block_tokens) - (
            write_minus_read * stable_block_tokens
        )
    return round(delta, 2)


def summarize_prompt_cache_checks(
    invocation_state: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a compact privacy-safe summary from per-call checks recorded on ``invocation_state``."""

    if not isinstance(invocation_state, Mapping):
        return {
            "model_calls": 0,
            "diverged_at": [],
            "cache_enabled_calls": 0,
            "cache_ttl": None,
            "stable_boundary_applied": False,
        }
    request_state = invocation_state.get("request_state")
    raw_checks = (
        request_state.get(PROMPT_CACHE_CHECKS_STATE_KEY)
        if isinstance(request_state, Mapping)
        else None
    )
    checks = [item for item in raw_checks if isinstance(item, Mapping)] if isinstance(raw_checks, list) else []
    latest_ttl: Optional[str] = None
    if checks:
        raw_ttl = checks[-1].get("cache_ttl")
        latest_ttl = str(raw_ttl) if raw_ttl else None
    return {
        "model_calls": len(checks),
        "diverged_at": [str(item.get("diverged_at") or "none") for item in checks],
        "cache_enabled_calls": sum(1 for item in checks if item.get("cache_enabled")),
        "cache_ttl": latest_ttl,
        "stable_boundary_applied": any(
            bool(item["stable_boundary_applied"])
            if "stable_boundary_applied" in item
            else int(item.get("dynamic_trailing_blocks") or 0) > 0
            for item in checks
        ),
    }


__all__ = [
    "ContextManifest",
    "DivergencePoint",
    "HISTORY_SECTION_NAMES",
    "PROMPT_CACHE_CHECKS_STATE_KEY",
    "PROMPT_CACHE_MESSAGE_MEMO_KEY",
    "PROMPT_CACHE_TURN_CONTEXT_KEY",
    "PrefixDivergenceResult",
    "PrefixDivergenceTracker",
    "PrefixSnapshot",
    "build_context_manifest",
    "compute_cache_cost_telemetry",
    "count_offloaded_tool_events",
    "digest_messages_memoized",
    "effective_dynamic_trailing_blocks",
    "is_prompt_cache_middleware_registered",
    "log_context_manifest",
    "register_prompt_cache_middleware",
    "sha256_canonical_json",
    "sha256_text",
    "short_digest",
    "summarize_prompt_cache_checks",
    "tracker_for_agent",
    "update_context_manifest_offloaded",
]
