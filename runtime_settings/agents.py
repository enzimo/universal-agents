"""Agents configuration and contracts."""

from __future__ import annotations
import copy
from functools import lru_cache
from typing import Any, Dict, Literal, Optional, TypeAlias, cast, get_args
from pydantic import BaseModel, Field, field_validator, model_validator
from runtime_settings.knowledge import KnowledgeSettings
from runtime_settings.memory import (
    MAX_FACT_SUMMARY_MAX_CHARS,
    MIN_FACT_SUMMARY_MAX_CHARS,
    MIN_FACT_SUMMARY_MIN_CHARS,
    MemoryConfig,
)
from ua_kernel.memory_defaults import DEFAULT_FACT_SUMMARY_MAX_CHARS, DEFAULT_FACT_SUMMARY_MIN_CHARS
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from runtime_settings.worker_pools import WorkerPoolsConfig
from runtime_settings.review_cleanup import ReviewCleanupSettings
from runtime_settings.stale_schedules import StaleScheduleSettings
from runtime_settings.stuck_tasks import StuckTaskSettings
from runtime_settings.timed_waits import (
    WAIT_MINUTES_CEILING,
    TimedWaitLimits,
    refuse_per_type_wait_limits,
)
from default_values import (
    AGENT_DEFAULTS,
    MAX_BLOB_RETENTION_DAYS,
    MAX_CHECKPOINT_INTERVAL_SECONDS,
    MAX_STEERING_ACCOUNT_WAIT_SECONDS,
    MAX_STEERING_HOLD_MARGIN_SECONDS,
    MAX_STEERING_HOLD_SECONDS,
    MAX_UNREACHABLE_OVERDUE_SECONDS,
    MIN_BLOB_RETENTION_DAYS,
    MIN_CHECKPOINT_INTERVAL_SECONDS,
    MIN_STEERING_ACCOUNT_WAIT_SECONDS,
    MIN_STEERING_HOLD_MARGIN_SECONDS,
    MIN_STEERING_HOLD_SECONDS,
    MIN_UNREACHABLE_OVERDUE_SECONDS,
)
from runtime_settings.common import (
    _default_conversation_compactor_config,
    _merge_missing_defaults,
    _normalize_external_mcp_server_list,
    validate_conversation_compactor_config,
)
from runtime_settings.values import whole_number
from runtime_settings.repeated_call_guard_contract import (
    DEFAULT_REPEATED_CALL_GUARD,
    REPEATED_CALL_GUARD_MODES,
    REPEATED_CALL_GUARD_OFF,
)
from runtime_settings.tool_presentation_contract import DEFAULT_TOOL_PRESENTATION, TOOL_PRESENTATIONS


TOOL_LIST_FIELDS = ("tool_allowlist", "tool_blocklist")
DEFAULT_TOPOLOGY_NAME = "hub_and_spoke"


@lru_cache(maxsize=1)
def _wire_topologies() -> frozenset[str]:
    """Lazily load canonical topology names from ``custom_messages.wire.kinds`` (C07)."""

    from custom_messages.wire.kinds import TOPOLOGIES

    return frozenset(TOPOLOGIES)


@lru_cache(maxsize=1)
def _cutoff_deadline_rules() -> tuple[str, ...]:
    """Lazily load canonical cutoff deadline rules from ``custom_messages.wire.models`` (C07)."""

    from custom_messages.wire.models import WorkContextDeadline

    return tuple(str(item) for item in get_args(WorkContextDeadline.model_fields["rule"].annotation))


def validate_allowed_topologies(value: Any) -> list[str]:
    """Validate team-wide ``agent.allowed_topologies`` against ``custom_messages.wire.kinds.TOPOLOGIES``."""

    if value is None:
        return [DEFAULT_TOPOLOGY_NAME]
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError("agent.allowed_topologies must be a list of topology names.")
    wire_topologies = _wire_topologies()
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, str):
            raise ValueError("agent.allowed_topologies entries must be topology name strings.")
        name = raw.strip()
        if not name:
            raise ValueError("agent.allowed_topologies entries must be non-empty topology names.")
        if name not in wire_topologies:
            valid = ", ".join(sorted(wire_topologies))
            raise ValueError(
                f"agent.allowed_topologies contains unknown topology {name!r}; expected one of: {valid}."
            )
        if name not in seen:
            seen.add(name)
            deduped.append(name)
    if not deduped or len(deduped) > len(wire_topologies):
        raise ValueError(
            f"agent.allowed_topologies must contain 1..{len(wire_topologies)} valid topology names."
        )
    if DEFAULT_TOPOLOGY_NAME not in deduped:
        raise ValueError(
            f"agent.allowed_topologies must include {DEFAULT_TOPOLOGY_NAME!r} as the active default topology."
        )
    return deduped


def refuse_per_type_allowed_topologies(agent_overrides: Any, agent_type: str = "<agent type>") -> None:
    """Refuse ``allowed_topologies`` inside per-agent-type overrides (team-wide setting only)."""

    if isinstance(agent_overrides, dict) and "allowed_topologies" in agent_overrides:
        raise ValueError(
            f"agent_types.{agent_type}.agent.allowed_topologies is not allowed: "
            "allowed_topologies is a team-wide setting under top-level agent.allowed_topologies."
        )


TEAM_STEERING_SETTING_FIELDS = (
    "steering_account_wait_seconds",
    "steering_hold_seconds",
    "steering_hold_margin_seconds",
)

TEAM_CUTOFF_WAITING_SETTING_FIELDS = (
    "unreachable_overdue_seconds",
    "checkpoint_interval_seconds",
    "cutoff_deadline_action",
)


def refuse_per_type_team_steering_settings(agent_overrides: Any, agent_type: str = "<agent type>") -> None:
    """Refuse team steering timer settings inside per-agent-type overrides (team-wide only)."""

    if not isinstance(agent_overrides, dict):
        return
    for field_name in TEAM_STEERING_SETTING_FIELDS:
        if field_name in agent_overrides:
            raise ValueError(
                f"agent_types.{agent_type}.agent.{field_name} is not allowed: "
                f"{field_name} is a team-wide setting under top-level agent.{field_name}."
            )


def refuse_per_type_cutoff_waiting_settings(agent_overrides: Any, agent_type: str = "<agent type>") -> None:
    """Refuse cut-off waiting-rule settings inside per-agent-type overrides (team-wide only)."""

    if not isinstance(agent_overrides, dict):
        return
    for field_name in TEAM_CUTOFF_WAITING_SETTING_FIELDS:
        if field_name in agent_overrides:
            raise ValueError(
                f"agent_types.{agent_type}.agent.{field_name} is not allowed: "
                f"{field_name} is a team-wide setting under top-level agent.{field_name}."
            )


CutoffDeadlineAction: TypeAlias = Literal["partial_result", "stop", "continue"]


def __getattr__(name: str) -> Any:
    if name == "CUTOFF_DEADLINE_RULES":
        return _cutoff_deadline_rules()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def validate_cutoff_deadline_action(value: Any) -> CutoffDeadlineAction:
    """Validate ``agent.cutoff_deadline_action`` against ``WorkContextDeadline.rule``."""

    rules = _cutoff_deadline_rules()
    if not isinstance(value, str):
        raise ValueError(
            "agent.cutoff_deadline_action must be one of "
            f"{', '.join(rules)}, not {value!r}."
        )
    cleaned = value.strip()
    if cleaned not in rules:
        raise ValueError(
            "agent.cutoff_deadline_action must be one of "
            f"{', '.join(rules)}, not {value!r}."
        )
    return cast(CutoffDeadlineAction, cleaned)


def check_tool_presentation(value: Optional[str]) -> Optional[str]:
    """``agent.tool_presentation`` must name one of the known ways of showing tools (or be unset in overrides)."""

    if value is None or value in TOOL_PRESENTATIONS:
        return value
    raise ValueError(f"agent.tool_presentation must be one of {', '.join(TOOL_PRESENTATIONS)}, not {value!r}.")


def check_repeated_call_guard(value: Any, *, allow_none: bool = False) -> Optional[str]:
    """``agent.repeated_call_guard`` must name one of the known guard modes (or be unset in overrides).

    YAML 1.1 parsers (including PyYAML ``safe_load``) decode an unquoted ``off`` as the boolean
    ``False``, so ``False`` is normalized to ``"off"``. ``True`` is refused because it does not
    name a mode (``observe`` vs ``enforce``).
    """

    if value is None:
        if allow_none:
            return None
        raise ValueError(
            f"agent.repeated_call_guard must be one of {', '.join(REPEATED_CALL_GUARD_MODES)}, not {value!r}."
        )
    if value is False:
        return REPEATED_CALL_GUARD_OFF
    if value is True:
        raise ValueError(
            f"agent.repeated_call_guard must be one of {', '.join(REPEATED_CALL_GUARD_MODES)}, not {value!r}."
        )
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in REPEATED_CALL_GUARD_MODES:
            return cleaned
    raise ValueError(
        f"agent.repeated_call_guard must be one of {', '.join(REPEATED_CALL_GUARD_MODES)}, not {value!r}."
    )


@lru_cache(maxsize=1)
def _tool_function_names() -> frozenset[str]:
    """The built-in tool functions an operator's allow and block lists can name (the release's tool catalog).

    MCP server tools are not filtered by these lists (custom_agents.tool_sync).
    Resolved through the wired ``ACCESS_CATALOG_PORT`` (P17a).
    """

    from runtime_settings._ports import ACCESS_CATALOG_PORT

    return ACCESS_CATALOG_PORT.require().builtin_tool_function_names()


def check_tool_names(field: str, names: Optional[list[str]]) -> Optional[list[str]]:
    """Refuse a tool list entry that names no tool function.

    The lists match exact function names, so a misspelled or renamed entry
    matched nothing: a block list quietly stopped blocking, and an allow list
    quietly hid a tool.
    """

    if not names:
        return names
    unknown = sorted({str(name) for name in names} - _tool_function_names())
    if unknown:
        raise ValueError(
            f"agent.{field} names {', '.join(unknown)}, which {'is' if len(unknown) == 1 else 'are'} not a tool "
            "function in this version. The functions are listed in ua_definitions/access/tools/functions.yaml; "
            "MCP server tools are not filtered by this list."
        )
    return names


_CODING_CLARITY_INT_FIELDS = (
    "frontier_trigger_tokens",
    "frontier_target_tokens",
    "small_window_cutoff_tokens",
    "small_trigger_tokens",
    "small_target_tokens",
    "min_batch_reduction_tokens",
)
_CODING_CLARITY_ALLOWED_KEYS = frozenset({"enabled", *_CODING_CLARITY_INT_FIELDS})


def validate_coding_clarity_clearing_config(
    value: Any,
    *,
    field_prefix: str = "agent.inner_loop_context.coding_clarity_clearing",
) -> Optional[Dict[str, Any]]:
    """Strictly validate ``inner_loop_context.coding_clarity_clearing`` settings."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(
            f"{field_prefix} must be a mapping of clearing options (got {type(value).__name__})."
        )
    unknown = sorted(set(value) - _CODING_CLARITY_ALLOWED_KEYS)
    if unknown:
        raise ValueError(
            f"{field_prefix} contains unknown option(s): {', '.join(unknown)}."
        )
    out = dict(value)
    if "enabled" in out and not isinstance(out["enabled"], bool):
        raise ValueError(
            f"{field_prefix}.enabled must be a boolean (true or false), not {type(out['enabled']).__name__}."
        )
    for key in _CODING_CLARITY_INT_FIELDS:
        if key not in out:
            continue
        raw = out[key]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise ValueError(f"{field_prefix}.{key} must be a positive integer.")
    frontier_trigger = out.get("frontier_trigger_tokens")
    frontier_target = out.get("frontier_target_tokens")
    if (
        isinstance(frontier_trigger, int)
        and isinstance(frontier_target, int)
        and frontier_target >= frontier_trigger
    ):
        raise ValueError(
            f"{field_prefix}.frontier_target_tokens ({frontier_target}) must be less than "
            f"frontier_trigger_tokens ({frontier_trigger})."
        )
    small_trigger = out.get("small_trigger_tokens")
    small_target = out.get("small_target_tokens")
    if (
        isinstance(small_trigger, int)
        and isinstance(small_target, int)
        and small_target >= small_trigger
    ):
        raise ValueError(
            f"{field_prefix}.small_target_tokens ({small_target}) must be less than "
            f"small_trigger_tokens ({small_trigger})."
        )
    return out


def validate_inner_loop_context_config(
    value: Any,
    *,
    merge_defaults: bool = False,
    field_prefix: str = "agent.inner_loop_context",
) -> Any:
    """Validate ``inner_loop_context`` (and optionally merge defaults)."""
    if value is None:
        if not merge_defaults:
            return None
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f"{field_prefix} must be a mapping (got {type(value).__name__}).")
    if "coding_clarity_clearing" in value:
        validate_coding_clarity_clearing_config(
            value["coding_clarity_clearing"],
            field_prefix=f"{field_prefix}.coding_clarity_clearing",
        )
    if not merge_defaults:
        return value
    merged = _merge_missing_defaults(
        value,
        copy.deepcopy(AGENT_DEFAULTS.inner_loop_context.value),
    )
    if "coding_clarity_clearing" in merged:
        merged["coding_clarity_clearing"] = validate_coding_clarity_clearing_config(
            merged["coding_clarity_clearing"],
            field_prefix=f"{field_prefix}.coding_clarity_clearing",
        )
    return merged


class AgentRuntimeDefaultsSettings(BaseModel):
    schedule_workers: ScheduleWorkersConfig = Field(default_factory=ScheduleWorkersConfig)
    worker_pools: WorkerPoolsConfig = Field(default_factory=WorkerPoolsConfig)
    max_deferred_messages: int = Field(
        default=AGENT_DEFAULTS.max_deferred_messages.value, ge=1
    )
    default_request_timezone: str = AGENT_DEFAULTS.default_request_timezone.value
    memory: MemoryConfig = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.memory.value),
        description=(
            "Memory plugin, pinned-memory, domain-topic, and review settings, including "
            f"review.fact_summary_min_chars (default {DEFAULT_FACT_SUMMARY_MIN_CHARS}, min {MIN_FACT_SUMMARY_MIN_CHARS}) and "
            f"review.fact_summary_max_chars (default {DEFAULT_FACT_SUMMARY_MAX_CHARS}, min {MIN_FACT_SUMMARY_MAX_CHARS}, "
            f"max {MAX_FACT_SUMMARY_MAX_CHARS}, strictly less than min_chars)."
        ),
    )
    knowledge: KnowledgeSettings = Field(default_factory=KnowledgeSettings)
    schedule_maintenance: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.schedule_maintenance.value)
    )
    max_queued_top_level_tasks: int = AGENT_DEFAULTS.max_queued_top_level_tasks.value
    task_queue_warning_threshold: int = (
        AGENT_DEFAULTS.task_queue_warning_threshold.value
    )
    subtask_timeout_seconds: Optional[float] = (
        AGENT_DEFAULTS.subtask_timeout_seconds.value
    )
    subtask_watchdog_interval_seconds: float = (
        AGENT_DEFAULTS.subtask_watchdog_interval_seconds.value
    )
    subtask_status_probe_timeout_seconds: float = (
        AGENT_DEFAULTS.subtask_status_probe_timeout_seconds.value
    )
    restart_executing_task_grace_seconds: Optional[float] = (
        AGENT_DEFAULTS.restart_executing_task_grace_seconds.value
    )
    # The operator's switch for checks between a person's separate requests
    # (storage.change_ledger). Not in the per-type overrides: one value for
    # every agent, and agents cannot stage it (OPERATOR_ONLY_RUNTIME_SETTINGS).
    request_conflict_checks: bool = AGENT_DEFAULTS.request_conflict_checks.value
    # How many days team services keep each owner's claim on a protocol 1 blob
    # in OBJ_UA1_BLOBS (departed people's blobs are deleted immediately). Not in
    # the per-type overrides: one value for the team, and agents cannot stage it
    # (OPERATOR_ONLY_RUNTIME_SETTINGS).
    blob_retention_days: int = AGENT_DEFAULTS.blob_retention_days.value
    # Team communication topologies allowed for new requests (11A.2). Not in per-type
    # overrides: one policy for the team, mirrored to UA1_TEAM_VIEW_<team>, and agents
    # cannot stage it (OPERATOR_ONLY_RUNTIME_SETTINGS).
    allowed_topologies: list[str] = Field(
        default_factory=lambda: list(AGENT_DEFAULTS.allowed_topologies.value)
    )
    # Team-wide intent-driven steering timers (Phase 4 Section 11A.4). Not in per-type
    # overrides: one policy for the team, and agents cannot stage them
    # (OPERATOR_ONLY_RUNTIME_SETTINGS).
    steering_account_wait_seconds: int = AGENT_DEFAULTS.steering_account_wait_seconds.value
    steering_hold_seconds: int = AGENT_DEFAULTS.steering_hold_seconds.value
    steering_hold_margin_seconds: int = AGENT_DEFAULTS.steering_hold_margin_seconds.value
    unreachable_overdue_seconds: int = AGENT_DEFAULTS.unreachable_overdue_seconds.value
    checkpoint_interval_seconds: int = AGENT_DEFAULTS.checkpoint_interval_seconds.value
    cutoff_deadline_action: CutoffDeadlineAction = cast(
        CutoffDeadlineAction,
        AGENT_DEFAULTS.cutoff_deadline_action.value,
    )
    same_role_runtime_takeover_enabled: bool = (
        AGENT_DEFAULTS.same_role_runtime_takeover_enabled.value
    )
    max_tool_calls_per_task: Optional[int] = (
        AGENT_DEFAULTS.max_tool_calls_per_task.value
    )
    max_tool_result_tokens_per_call: Optional[int] = (
        AGENT_DEFAULTS.max_tool_result_tokens_per_call.value
    )
    # How long a task may pause itself in total (runtime_settings.timed_waits).
    # One limit for every agent: a per-type override is refused in both files
    # (AgentRuntimeOverrideSettings and config_loader.resolve_agent_type_settings),
    # and agents cannot stage it (OPERATOR_ONLY_RUNTIME_SETTINGS).
    max_wait_minutes_without_approval: int = Field(
        default=AGENT_DEFAULTS.max_wait_minutes_without_approval.value,
        ge=1,
        le=WAIT_MINUTES_CEILING,
    )
    max_wait_minutes_with_approval: int = Field(
        default=AGENT_DEFAULTS.max_wait_minutes_with_approval.value,
        ge=1,
        le=WAIT_MINUTES_CEILING,
    )
    runtime_budget_policy: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(
            AGENT_DEFAULTS.runtime_budget_policy.value
        )
    )
    turn_action_outbox: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.turn_action_outbox.value)
    )
    runtime_coordinator: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.runtime_coordinator.value)
    )
    mid_turn_steering: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.mid_turn_steering.value)
    )
    inner_loop_context: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.inner_loop_context.value)
    )
    context_engine: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.context_engine.value)
    )
    debug: Dict[str, Any] = Field(
        default_factory=lambda: copy.deepcopy(AGENT_DEFAULTS.debug.value)
    )
    structured_output_failure_threshold: Optional[int] = (
        AGENT_DEFAULTS.structured_output_failure_threshold.value
    )
    deferred_message_warning_threshold: int = (
        AGENT_DEFAULTS.deferred_message_warning_threshold.value
    )
    conversation_compactor: Dict[str, Any] = Field(
        default_factory=_default_conversation_compactor_config
    )
    conversation_summary_generator_type: str = (
        AGENT_DEFAULTS.conversation_summary_generator_type.value
    )
    tool_allowlist: Optional[list[str]] = None
    tool_blocklist: list[str] = Field(default_factory=list)
    tool_presentation: str = DEFAULT_TOOL_PRESENTATION
    repeated_call_guard: str = DEFAULT_REPEATED_CALL_GUARD
    external_mcp_servers: list[Dict[str, Any]] = Field(default_factory=list)
    agent_definition_paths: list[str] = Field(default_factory=list)
    prompt_skill_description_exclusions: list[str] = Field(default_factory=list)
    prompt_skill_description_limit: int = Field(
        default=AGENT_DEFAULTS.prompt_skill_description_limit.value,
        ge=1,
    )
    result_transformer: Optional[str] = None

    @field_validator("blob_retention_days", mode="before")
    @classmethod
    def _validate_blob_retention_days(cls, value: Any) -> int:
        return whole_number(
            value,
            name="agent.blob_retention_days",
            least=MIN_BLOB_RETENTION_DAYS,
            most=MAX_BLOB_RETENTION_DAYS,
        )

    @field_validator("allowed_topologies", mode="before")
    @classmethod
    def _validate_allowed_topologies(cls, value: Any) -> list[str]:
        return validate_allowed_topologies(value)

    @field_validator("steering_account_wait_seconds", mode="before")
    @classmethod
    def _validate_steering_account_wait_seconds(cls, value: Any) -> int:
        return whole_number(
            value,
            name="agent.steering_account_wait_seconds",
            least=MIN_STEERING_ACCOUNT_WAIT_SECONDS,
            most=MAX_STEERING_ACCOUNT_WAIT_SECONDS,
        )

    @field_validator("steering_hold_seconds", mode="before")
    @classmethod
    def _validate_steering_hold_seconds(cls, value: Any) -> int:
        return whole_number(
            value,
            name="agent.steering_hold_seconds",
            least=MIN_STEERING_HOLD_SECONDS,
            most=MAX_STEERING_HOLD_SECONDS,
        )

    @field_validator("steering_hold_margin_seconds", mode="before")
    @classmethod
    def _validate_steering_hold_margin_seconds(cls, value: Any) -> int:
        return whole_number(
            value,
            name="agent.steering_hold_margin_seconds",
            least=MIN_STEERING_HOLD_MARGIN_SECONDS,
            most=MAX_STEERING_HOLD_MARGIN_SECONDS,
        )

    @field_validator("unreachable_overdue_seconds", mode="before")
    @classmethod
    def _validate_unreachable_overdue_seconds(cls, value: Any) -> int:
        return whole_number(
            value,
            name="agent.unreachable_overdue_seconds",
            least=MIN_UNREACHABLE_OVERDUE_SECONDS,
            most=MAX_UNREACHABLE_OVERDUE_SECONDS,
        )

    @field_validator("checkpoint_interval_seconds", mode="before")
    @classmethod
    def _validate_checkpoint_interval_seconds(cls, value: Any) -> int:
        return whole_number(
            value,
            name="agent.checkpoint_interval_seconds",
            least=MIN_CHECKPOINT_INTERVAL_SECONDS,
            most=MAX_CHECKPOINT_INTERVAL_SECONDS,
        )

    @field_validator("cutoff_deadline_action", mode="before")
    @classmethod
    def _validate_cutoff_deadline_action(cls, value: Any) -> CutoffDeadlineAction:
        return validate_cutoff_deadline_action(value)

    @field_validator(*TOOL_LIST_FIELDS)
    @classmethod
    def _known_tool_names(cls, value: Optional[list[str]], info: Any) -> Optional[list[str]]:
        return check_tool_names(info.field_name, value)

    @field_validator("tool_presentation")
    @classmethod
    def _known_tool_presentation(cls, value: Optional[str]) -> Optional[str]:
        return check_tool_presentation(value)

    @field_validator("repeated_call_guard", mode="before")
    @classmethod
    def _known_repeated_call_guard(cls, value: Any) -> str:
        resolved = check_repeated_call_guard(value, allow_none=False)
        assert resolved is not None
        return resolved

    @model_validator(mode="after")
    def _valid_wait_limits(self) -> "AgentRuntimeDefaultsSettings":
        self.timed_wait_limits()
        if self.steering_account_wait_seconds >= self.steering_hold_seconds:
            raise ValueError(
                "agent.steering_account_wait_seconds "
                f"({self.steering_account_wait_seconds}) must be less than "
                f"agent.steering_hold_seconds ({self.steering_hold_seconds})."
            )
        return self

    def timed_wait_limits(self) -> TimedWaitLimits:
        """The two wait limits as one checked value (refuses a configuration that breaks their rules)."""
        return TimedWaitLimits(
            without_approval=self.max_wait_minutes_without_approval,
            with_approval=self.max_wait_minutes_with_approval,
        )

    @field_validator("external_mcp_servers", mode="before")
    @classmethod
    def _normalize_external_mcp_servers(cls, value: Any) -> Any:
        return _normalize_external_mcp_server_list(value, preserve_none=False)

    @field_validator("memory", mode="before")
    @classmethod
    def _merge_memory_defaults(cls, value: Any) -> Any:
        return _merge_missing_defaults(
            value or {},
            copy.deepcopy(AGENT_DEFAULTS.memory.value),
        )

    @field_validator("schedule_maintenance", mode="before")
    @classmethod
    def _merge_schedule_maintenance_defaults(cls, value: Any) -> Any:
        merged = _merge_missing_defaults(
            value or {},
            copy.deepcopy(AGENT_DEFAULTS.schedule_maintenance.value),
        )
        merged["memory_review_cleanup"] = ReviewCleanupSettings.model_validate(
            merged.get("memory_review_cleanup") or {}
        ).model_dump()
        merged["stale_schedules"] = StaleScheduleSettings.model_validate(
            merged.get("stale_schedules") or {}
        ).model_dump()
        merged["stuck_tasks"] = StuckTaskSettings.model_validate(
            merged.get("stuck_tasks") or {}
        ).model_dump()
        return merged

    @field_validator("inner_loop_context", mode="before")
    @classmethod
    def _merge_inner_loop_context_defaults(cls, value: Any) -> Any:
        return validate_inner_loop_context_config(value, merge_defaults=True)

    @field_validator("runtime_budget_policy", mode="before")
    @classmethod
    def _merge_runtime_budget_policy_defaults(cls, value: Any) -> Any:
        return _merge_missing_defaults(
            value or {},
            copy.deepcopy(AGENT_DEFAULTS.runtime_budget_policy.value),
        )

    @field_validator("turn_action_outbox", mode="before")
    @classmethod
    def _merge_turn_action_outbox_defaults(cls, value: Any) -> Any:
        return _merge_missing_defaults(
            value or {},
            copy.deepcopy(AGENT_DEFAULTS.turn_action_outbox.value),
        )

    @field_validator("runtime_coordinator", mode="before")
    @classmethod
    def _merge_runtime_coordinator_defaults(cls, value: Any) -> Any:
        return _merge_missing_defaults(
            value or {},
            copy.deepcopy(AGENT_DEFAULTS.runtime_coordinator.value),
        )

    @field_validator("mid_turn_steering", mode="before")
    @classmethod
    def _merge_mid_turn_steering_defaults(cls, value: Any) -> Any:
        return _merge_missing_defaults(
            value or {},
            copy.deepcopy(AGENT_DEFAULTS.mid_turn_steering.value),
        )

    @field_validator("context_engine", mode="before")
    @classmethod
    def _merge_context_engine_defaults(cls, value: Any) -> Any:
        return _merge_missing_defaults(
            value or {},
            copy.deepcopy(AGENT_DEFAULTS.context_engine.value),
        )

    @field_validator("conversation_compactor", mode="before")
    @classmethod
    def _merge_conversation_compactor_defaults(cls, value: Any) -> Any:
        normalized_input = validate_conversation_compactor_config(value) if isinstance(value, dict) else (value or {})
        merged = _merge_missing_defaults(
            normalized_input,
            _default_conversation_compactor_config(),
        )
        return validate_conversation_compactor_config(merged)

    @field_validator("debug", mode="before")
    @classmethod
    def _merge_debug_defaults(cls, value: Any) -> Any:
        return _merge_missing_defaults(
            value or {},
            copy.deepcopy(AGENT_DEFAULTS.debug.value),
        )


class AgentRuntimeOverrideSettings(BaseModel):
    schedule_worker_rules: Optional[Dict[str, Any]] = None

    @model_validator(mode="before")
    @classmethod
    def _no_per_type_wait_limits(cls, value: Any) -> Any:
        # Unknown keys are otherwise dropped without a word; these must not be.
        if isinstance(value, dict):
            refuse_per_type_wait_limits(value)
            refuse_per_type_allowed_topologies(value)
            refuse_per_type_team_steering_settings(value)
            refuse_per_type_cutoff_waiting_settings(value)
        return value

    @field_validator("schedule_worker_rules")
    @classmethod
    def validate_schedule_worker_rules(cls, value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        from custom_messages.contracts.schedule_worker_v1 import ScheduleWorkerRulesV1

        if value is not None:
            ScheduleWorkerRulesV1.model_validate(value)
        return value

    max_deferred_messages: Optional[int] = Field(default=None, ge=1)
    memory: Optional[MemoryConfig] = None
    max_queued_top_level_tasks: Optional[int] = None
    task_queue_warning_threshold: Optional[int] = None
    subtask_timeout_seconds: Optional[float] = None
    subtask_watchdog_interval_seconds: Optional[float] = None
    subtask_status_probe_timeout_seconds: Optional[float] = None
    restart_executing_task_grace_seconds: Optional[float] = None
    same_role_runtime_takeover_enabled: Optional[bool] = None
    max_tool_calls_per_task: Optional[int] = None
    max_tool_result_tokens_per_call: Optional[int] = None
    runtime_budget_policy: Optional[Dict[str, Any]] = None
    turn_action_outbox: Optional[Dict[str, Any]] = None
    runtime_coordinator: Optional[Dict[str, Any]] = None
    mid_turn_steering: Optional[Dict[str, Any]] = None
    inner_loop_context: Optional[Dict[str, Any]] = None
    context_engine: Optional[Dict[str, Any]] = None
    debug: Optional[Dict[str, Any]] = None
    structured_output_failure_threshold: Optional[int] = None
    deferred_message_warning_threshold: Optional[int] = None
    conversation_compactor: Optional[Dict[str, Any]] = None
    conversation_summary_generator_type: Optional[str] = None
    tool_allowlist: Optional[list[str]] = None
    tool_blocklist: Optional[list[str]] = None
    tool_presentation: Optional[str] = None
    repeated_call_guard: Optional[str] = None
    external_mcp_servers: Optional[list[Dict[str, Any]]] = None
    agent_definition_paths: Optional[list[str]] = None
    prompt_skill_description_exclusions: Optional[list[str]] = None
    prompt_skill_description_limit: Optional[int] = Field(default=None, ge=1)
    result_transformer: Optional[str] = None

    @field_validator(*TOOL_LIST_FIELDS)
    @classmethod
    def _known_tool_names(cls, value: Optional[list[str]], info: Any) -> Optional[list[str]]:
        return check_tool_names(info.field_name, value)

    @field_validator("tool_presentation")
    @classmethod
    def _known_tool_presentation(cls, value: Optional[str]) -> Optional[str]:
        return check_tool_presentation(value)

    @field_validator("repeated_call_guard", mode="before")
    @classmethod
    def _known_repeated_call_guard_override(cls, value: Any) -> Optional[str]:
        return check_repeated_call_guard(value, allow_none=True)

    @field_validator("conversation_compactor", mode="before")
    @classmethod
    def _validate_override_conversation_compactor(cls, value: Any) -> Any:
        return validate_conversation_compactor_config(value)

    @field_validator("inner_loop_context", mode="before")
    @classmethod
    def _validate_override_inner_loop_context(cls, value: Any) -> Any:
        return validate_inner_loop_context_config(
            value,
            merge_defaults=False,
            field_prefix="agent_types.<agent_type>.agent.inner_loop_context",
        )

    @field_validator("external_mcp_servers", mode="before")
    @classmethod
    def _normalize_external_mcp_servers(cls, value: Any) -> Any:
        return _normalize_external_mcp_server_list(value, preserve_none=True)
