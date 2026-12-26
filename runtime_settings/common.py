"""Common configuration and contracts."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Final, Optional

from default_values import CONVERSATION_COMPACTION_DEFAULTS, INTERACTIVE_APP_DEFAULTS

_LOGGER = logging.getLogger(__name__)

RETIRED_THREAD_WINDOW_KEYS: Final[tuple[str, ...]] = (
    "recent_full_turns",
    "per_turn_summary_max_tokens",
)
RETIRED_THREAD_WINDOW_SETTINGS: Final[tuple[tuple[str, ...], ...]] = tuple(
    ("agent", "context_engine", "thread_window", key) for key in RETIRED_THREAD_WINDOW_KEYS
)
RETIRED_MEMORY_GRAPH_AGENT_KEY: Final[str] = "memory_graph_enabled"
RETIRED_MEMORY_GRAPH_SETTINGS: Final[tuple[tuple[str, ...], ...]] = (
    ("agent", RETIRED_MEMORY_GRAPH_AGENT_KEY),
)
RETIRED_SQLITE_VECTOR_PATHS: Final[tuple[tuple[str, ...], ...]] = (
    ("storage", "sqlite", "vector"),
    ("state", "storage", "sqlite", "vector"),
)
_LEGACY_DEFAULT_MAX_TURNS_TO_LOAD: Final[int] = 100
_LEGACY_DEFAULT_MAX_RECENT_TURNS: Final[int] = 8
VALID_COMPACTOR_TYPES: Final[frozenset[str]] = frozenset(
    {"llm_summarizing", "heuristic_sliding_window", "noop"}
)
_COMPACTOR_TYPE_ALIASES: Final[dict[str, str]] = {
    "llm": "llm_summarizing",
    "llm_backed": "llm_summarizing",
    "llm_summarizing": "llm_summarizing",
    "heuristic": "heuristic_sliding_window",
    "heuristic_sliding_window": "heuristic_sliding_window",
    "none": "noop",
    "noop": "noop",
}
VALID_COMPACTION_WORKLOAD_PROFILES: Final[frozenset[str]] = frozenset(
    {"chat", "objective", "coding", "research", "operations"}
)


TELEGRAM_MANAGER_OFFLINE_POLICY_NOTIFY = "notify"


TELEGRAM_MANAGER_OFFLINE_POLICY_PAUSE_POLLING = "pause_telegram_polling"


DEFAULT_TELEGRAM_MANAGER_OFFLINE_POLICY = (
    INTERACTIVE_APP_DEFAULTS.telegram_manager_offline_policy.value
)


DEFAULT_DISCORD_GROUP_POLICY = INTERACTIVE_APP_DEFAULTS.group_policy.value


REMOVED_PUBLIC_URL_ENV_VARS = (
    "USER_DOCS_BIND_HOST",
    "USER_DOCS_BIND_PORT",
    "USER_DOCS_BASE_URL",
    "USER_DOCS_ROOT",
    "USER_DOCS_SKILLS_DIR",
    "WEBSITE_APP_ENABLED",
    "WEBSITE_APP_BIND_HOST",
    "WEBSITE_APP_BIND_PORT",
    "WEBSITE_APP_BASE_URL",
    "WEBSITE_APP_SITES_DIR",
    "SECURE_TOOL_BROKER_PUBLIC_BASE_URL",
)


def _normalized_optional_string(value: Optional[str]) -> Optional[str]:
    normalized = str(value or "").strip()
    return normalized or None


# Keys an external_mcp_servers entry no longer has. continue_on_error went when
# agents started loading servers before model calls with bounded retries: a
# server that does not answer never stops an agent from starting any more.
_REMOVED_MCP_SERVER_KEYS = {
    "continue_on_error": (
        "is no longer used: agents load MCP servers before model calls and retry a server that does not "
        "answer (mcp.load_retry_window_minutes), so it never stops an agent from starting. Delete the key; "
        "the server's definition then changes and it waits for approval in Settings again"
    ),
}


def removed_mcp_server_keys(servers: Any) -> list[str]:
    """``<name>.<key>`` for each removed key in an external_mcp_servers list (never raises)."""

    found: list[str] = []
    for index, entry in enumerate(servers if isinstance(servers, list) else []):
        if not isinstance(entry, dict):
            continue
        name = entry.get("name") or f"#{index + 1}"
        found += [f"{name}.{key}" for key in _REMOVED_MCP_SERVER_KEYS if key in entry]
    return found


def _normalize_external_mcp_server_list(value: Any, *, preserve_none: bool) -> Any:
    if value is None:
        return None if preserve_none else []
    if isinstance(value, dict) and not value:
        return []
    for index, entry in enumerate(value if isinstance(value, list) else []):
        if isinstance(entry, dict):
            _refuse_removed_mcp_server_parts(entry, entry.get("name") or f"#{index + 1}")
    return value


def _refuse_removed_mcp_server_parts(entry: Dict[str, Any], name: str) -> None:
    """Refuse removed keys, and headers that still read a key now kept in the credential store."""

    from runtime_settings.services import removed_key_references

    for key, why in _REMOVED_MCP_SERVER_KEYS.items():
        if key in entry:
            raise ValueError(f"external_mcp_servers entry {name}: {key} {why}.")
    references = removed_key_references(entry)
    if references:
        raise ValueError(
            f"external_mcp_servers entry {name} reads a key that is no longer an environment variable "
            f"({', '.join(references)}). Replace that header with a credential slot, for example "
            "credential_injections: [{target_kind: header, target_name: Authorization, field_name: api_token, "
            f"template: 'Bearer {{value}}'}}], then link the key with /link mcp:{name} team."
        )


def _render_url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _normalized_string_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        values = [value]
    normalized: list[str] = []
    for raw in values:
        item = str(raw or "").strip()
        if item:
            normalized.append(item)
    return normalized


def _merge_missing_defaults(existing: Any, defaults: Any) -> Any:
    """Return defaults filled with existing values, preserving existing nested config."""
    if not isinstance(existing, dict) or not isinstance(defaults, dict):
        return existing
    merged = dict(defaults)
    for key, value in existing.items():
        if key in merged:
            merged[key] = _merge_missing_defaults(value, merged[key])
        else:
            merged[key] = value
    return merged


def _default_conversation_compactor_config() -> Dict[str, Any]:
    return {
        "type": CONVERSATION_COMPACTION_DEFAULTS.compactor_type.value,
        "options": {
            "trigger_ratio": CONVERSATION_COMPACTION_DEFAULTS.trigger_ratio.value,
            "target_ratio": CONVERSATION_COMPACTION_DEFAULTS.target_ratio.value,
            "min_recent_turns": CONVERSATION_COMPACTION_DEFAULTS.min_recent_turns.value,
            "max_recent_turns": CONVERSATION_COMPACTION_DEFAULTS.max_recent_turns.value,
            "workload_profile": CONVERSATION_COMPACTION_DEFAULTS.workload_profile.value,
            "max_active_history_tokens": CONVERSATION_COMPACTION_DEFAULTS.max_active_history_tokens.value,
            "target_active_history_tokens": CONVERSATION_COMPACTION_DEFAULTS.target_active_history_tokens.value,
            "target_recent_turns": CONVERSATION_COMPACTION_DEFAULTS.target_recent_turns.value,
            "min_batch_turns": CONVERSATION_COMPACTION_DEFAULTS.min_batch_turns.value,
            "warm_compaction_enabled": CONVERSATION_COMPACTION_DEFAULTS.warm_compaction_enabled.value,
            "compaction_timeout_seconds": CONVERSATION_COMPACTION_DEFAULTS.compaction_timeout_seconds.value,
        },
    }


def _upgrade_thread_window_block(
    context_engine: Any,
    *,
    prefix: str,
    removed: list[str],
    updated: list[str],
) -> None:
    if not isinstance(context_engine, dict):
        return
    tw = context_engine.get("thread_window")
    if not isinstance(tw, dict):
        return
    cleaned = dict(tw)
    for key in RETIRED_THREAD_WINDOW_KEYS:
        if key in cleaned:
            cleaned.pop(key, None)
            dotted = f"{prefix}.context_engine.thread_window.{key}"
            removed.append(dotted)
            _LOGGER.info(
                "Removed retired thread-window setting replaced by native conversation history. "
                "event=config_retired_setting_removed setting=%s",
                dotted,
            )
    if cleaned.get("max_turns_to_load") == _LEGACY_DEFAULT_MAX_TURNS_TO_LOAD:
        cleaned["max_turns_to_load"] = None
        updated.append(f"{prefix}.context_engine.thread_window.max_turns_to_load")
    context_engine["thread_window"] = cleaned


def _upgrade_compactor_block(
    compactor: Any,
    *,
    prefix: str,
    updated: list[str],
    upgrade_default_type: bool = True,
) -> None:
    if not isinstance(compactor, dict):
        return
    updated_block = dict(compactor)
    raw_type = str(updated_block.get("type") or "").strip().lower()
    raw_options = updated_block.get("options")
    options = dict(raw_options) if isinstance(raw_options, dict) else {}

    legacy_default_options = (
        options.get("trigger_ratio", 0.75) == 0.75
        and options.get("target_ratio", 0.50) == 0.50
        and options.get("min_recent_turns", 3) == 3
        and options.get("max_recent_turns", _LEGACY_DEFAULT_MAX_RECENT_TURNS)
        == _LEGACY_DEFAULT_MAX_RECENT_TURNS
        and not any(
            k not in {"trigger_ratio", "target_ratio", "min_recent_turns", "max_recent_turns"}
            for k in options
        )
    )
    if upgrade_default_type and raw_type == "heuristic_sliding_window" and legacy_default_options:
        updated_block["type"] = CONVERSATION_COMPACTION_DEFAULTS.compactor_type.value
        updated.append(f"{prefix}.conversation_compactor.type")
    if options.get("max_recent_turns") == _LEGACY_DEFAULT_MAX_RECENT_TURNS:
        options["max_recent_turns"] = None
        updated.append(f"{prefix}.conversation_compactor.options.max_recent_turns")
    if isinstance(raw_options, dict):
        updated_block["options"] = options
    compactor.clear()
    compactor.update(updated_block)


def upgrade_retired_thread_window_and_compaction_settings(
    config: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Drop retired thread_window keys and migrate legacy compaction/history defaults in place.

    Preserves explicit operator overrides (for example ``noop``, custom ``max_turns_to_load != 100``,
    per-agent-type ``conversation_compactor.type`` entries, or customized ``heuristic_sliding_window`` options).
    """

    removed: list[str] = []
    updated: list[str] = []
    agent = config.get("agent")
    if isinstance(agent, dict):
        _upgrade_thread_window_block(
            agent.get("context_engine"),
            prefix="agent",
            removed=removed,
            updated=updated,
        )
        _upgrade_compactor_block(
            agent.get("conversation_compactor"),
            prefix="agent",
            updated=updated,
            upgrade_default_type=True,
        )
    agent_types = config.get("agent_types")
    if isinstance(agent_types, dict):
        for agent_type, override in agent_types.items():
            if not isinstance(override, dict):
                continue
            nested_agent = override.get("agent") if isinstance(override.get("agent"), dict) else override
            _upgrade_thread_window_block(
                nested_agent.get("context_engine"),
                prefix=f"agent_types.{agent_type}",
                removed=removed,
                updated=updated,
            )
            _upgrade_compactor_block(
                nested_agent.get("conversation_compactor"),
                prefix=f"agent_types.{agent_type}",
                updated=updated,
                upgrade_default_type=False,
            )
    return tuple(removed), tuple(updated)


def _require_non_bool_int(
    value: Any,
    *,
    setting: str,
    minimum: int,
    allow_numeric_string: bool = False,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{setting} must be an integer >= {minimum} (got {value!r}).")
    parsed: Any = value
    if allow_numeric_string and isinstance(value, str):
        stripped = value.strip()
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise ValueError(f"{setting} must be an integer >= {minimum} (got {value!r}).") from exc
    if not isinstance(parsed, int) or parsed < minimum:
        raise ValueError(f"{setting} must be an integer >= {minimum} (got {value!r}).")
    return parsed


def _require_non_bool_float(
    value: Any,
    *,
    setting: str,
    gt: float = 0.0,
    le: Optional[float] = None,
    allow_numeric_string: bool = False,
    clamp_max: Optional[float] = None,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{setting} must be a number (got {value!r}).")
    parsed: Any = value
    if allow_numeric_string and isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{setting} must be a number (got {value!r}).") from exc
    if not isinstance(parsed, (int, float)):
        raise ValueError(f"{setting} must be a number (got {value!r}).")
    fval = float(parsed)
    if not math.isfinite(fval):
        raise ValueError(f"{setting} must be a finite number (got {value!r}).")
    if clamp_max is not None and fval > clamp_max:
        _LOGGER.warning(
            "Clamping legacy compaction ratio above %.2f to %.2f. event=compactor_ratio_clamped setting=%s original=%s",
            clamp_max,
            clamp_max,
            setting,
            value,
        )
        return clamp_max
    if fval <= gt or (le is not None and fval > le):
        bound = f"in ({gt}, {le}]" if le is not None else f"> {gt}"
        raise ValueError(f"{setting} must be {bound} (got {value!r}).")
    return fval


def _normalize_compactor_options_domain_alias(
    opts: dict[str, Any],
    *,
    prefix: str,
) -> None:
    """Normalize ``domain_profile`` alias to ``workload_profile`` within one options mapping."""

    if opts.get("domain_profile") is None:
        return
    raw_domain = opts["domain_profile"]
    if (
        not isinstance(raw_domain, str)
        or raw_domain.strip().lower() not in VALID_COMPACTION_WORKLOAD_PROFILES
    ):
        raise ValueError(
            f"{prefix}.options.domain_profile must be one of "
            f"{sorted(VALID_COMPACTION_WORKLOAD_PROFILES)} (got {raw_domain!r})."
        )
    norm_domain = raw_domain.strip().lower()
    if opts.get("workload_profile") is not None:
        raw_wp = opts["workload_profile"]
        if (
            not isinstance(raw_wp, str)
            or raw_wp.strip().lower() not in VALID_COMPACTION_WORKLOAD_PROFILES
        ):
            raise ValueError(
                f"{prefix}.options.workload_profile must be one of "
                f"{sorted(VALID_COMPACTION_WORKLOAD_PROFILES)} (got {raw_wp!r})."
            )
        if raw_wp.strip().lower() != norm_domain:
            raise ValueError(
                f"{prefix}.options.workload_profile ({raw_wp!r}) and "
                f"domain_profile ({raw_domain!r}) disagree."
            )
    opts["workload_profile"] = norm_domain
    opts.pop("domain_profile", None)


def normalize_compactor_domain_profile_aliases(raw_config: Any) -> Any:
    """Normalize ``domain_profile`` -> ``workload_profile`` once per source before merging layers."""

    if not isinstance(raw_config, dict):
        return raw_config
    agent_section = raw_config.get("agent")
    if isinstance(agent_section, dict):
        comp = agent_section.get("conversation_compactor")
        if isinstance(comp, dict) and isinstance(comp.get("options"), dict):
            _normalize_compactor_options_domain_alias(
                comp["options"], prefix="agent.conversation_compactor"
            )
    agent_types = raw_config.get("agent_types")
    if isinstance(agent_types, dict):
        for type_name, entry in agent_types.items():
            if not isinstance(entry, dict):
                continue
            t_agent = entry.get("agent")
            if not isinstance(t_agent, dict):
                continue
            t_comp = t_agent.get("conversation_compactor")
            if isinstance(t_comp, dict) and isinstance(t_comp.get("options"), dict):
                _normalize_compactor_options_domain_alias(
                    t_comp["options"],
                    prefix=f"agent_types.{type_name}.agent.conversation_compactor",
                )
    return raw_config


def validate_conversation_compactor_config(
    value: Any,
    *,
    prefix: str = "agent.conversation_compactor",
) -> Any:
    """Validate conversation_compactor type and options, preserving earlier-release compatibility."""

    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{prefix} must be a mapping (got {type(value).__name__}).")
    cleaned = dict(value)
    if "type" in cleaned and cleaned["type"] is not None:
        raw_type = cleaned["type"]
        if not isinstance(raw_type, str):
            raise ValueError(
                f"{prefix}.type must be one of {sorted(VALID_COMPACTOR_TYPES)} (got {raw_type!r})."
            )
        canonical_type = _COMPACTOR_TYPE_ALIASES.get(raw_type.strip().lower())
        if canonical_type is None:
            raise ValueError(
                f"{prefix}.type must be one of {sorted(VALID_COMPACTOR_TYPES)} (got {raw_type!r})."
            )
        cleaned["type"] = canonical_type
    raw_options = cleaned.get("options")
    if raw_options is None:
        return cleaned
    if not isinstance(raw_options, dict):
        raise ValueError(f"{prefix}.options must be a mapping (got {type(raw_options).__name__}).")
    opts = dict(raw_options)
    _normalize_compactor_options_domain_alias(opts, prefix=prefix)
    if opts.get("workload_profile") is not None:
        raw_profile = opts["workload_profile"]
        if (
            not isinstance(raw_profile, str)
            or raw_profile.strip().lower() not in VALID_COMPACTION_WORKLOAD_PROFILES
        ):
            raise ValueError(
                f"{prefix}.options.workload_profile must be one of "
                f"{sorted(VALID_COMPACTION_WORKLOAD_PROFILES)} (got {raw_profile!r})."
            )
        opts["workload_profile"] = raw_profile.strip().lower()
    # Earlier-release options: accept whole-number strings, clamp ratios > 1.0 with a warning,
    # and treat 0 as disabled (None) for trigger_turn_count / trigger_message_count.
    for ratio_key in ("trigger_ratio", "target_ratio"):
        if opts.get(ratio_key) is not None:
            opts[ratio_key] = _require_non_bool_float(
                opts[ratio_key],
                setting=f"{prefix}.options.{ratio_key}",
                gt=0.0,
                allow_numeric_string=True,
                clamp_max=1.0,
            )
    for legacy_non_neg_key in ("min_recent_turns", "max_recent_turns"):
        if opts.get(legacy_non_neg_key) is not None:
            opts[legacy_non_neg_key] = _require_non_bool_int(
                opts[legacy_non_neg_key],
                setting=f"{prefix}.options.{legacy_non_neg_key}",
                minimum=0,
                allow_numeric_string=True,
            )
    for legacy_trigger_key in ("trigger_turn_count", "trigger_message_count"):
        if opts.get(legacy_trigger_key) is not None:
            parsed_trigger = _require_non_bool_int(
                opts[legacy_trigger_key],
                setting=f"{prefix}.options.{legacy_trigger_key}",
                minimum=0,
                allow_numeric_string=True,
            )
            opts[legacy_trigger_key] = None if parsed_trigger == 0 else parsed_trigger
    # New watermark batch compaction options: strictly validated.
    if opts.get("target_recent_turns") is not None:
        opts["target_recent_turns"] = _require_non_bool_int(
            opts["target_recent_turns"],
            setting=f"{prefix}.options.target_recent_turns",
            minimum=0,
        )
    for new_pos_int_key in (
        "max_active_history_tokens",
        "target_active_history_tokens",
        "min_batch_turns",
    ):
        if opts.get(new_pos_int_key) is not None:
            opts[new_pos_int_key] = _require_non_bool_int(
                opts[new_pos_int_key],
                setting=f"{prefix}.options.{new_pos_int_key}",
                minimum=1,
            )
    if opts.get("warm_compaction_enabled") is not None:
        if not isinstance(opts["warm_compaction_enabled"], bool):
            raise ValueError(
                f"{prefix}.options.warm_compaction_enabled must be a boolean "
                f"(got {opts['warm_compaction_enabled']!r})."
            )
    if opts.get("compaction_timeout_seconds") is not None:
        opts["compaction_timeout_seconds"] = _require_non_bool_float(
            opts["compaction_timeout_seconds"],
            setting=f"{prefix}.options.compaction_timeout_seconds",
            gt=0.0,
        )
    cleaned["options"] = opts
    return cleaned


def is_retired_thread_window_setting_path(path: tuple[str, ...]) -> bool:
    """Return True if a dotted setting path names a retired thread_window key."""

    if path in RETIRED_THREAD_WINDOW_SETTINGS:
        return True
    if (
        len(path) >= 4
        and path[0] == "agent_types"
        and path[-3] == "context_engine"
        and path[-2] == "thread_window"
        and path[-1] in RETIRED_THREAD_WINDOW_KEYS
    ):
        return True
    return False


def refuse_retired_thread_window_settings(config: Any) -> None:
    """Fail closed when current-schema configs still declare retired thread_window keys."""

    if not isinstance(config, dict):
        return

    def _check_block(context_engine: Any, prefix: str) -> None:
        if not isinstance(context_engine, dict):
            return
        tw = context_engine.get("thread_window")
        if not isinstance(tw, dict):
            return
        for key in RETIRED_THREAD_WINDOW_KEYS:
            if key in tw:
                raise ValueError(
                    f"{prefix}.context_engine.thread_window.{key} has been removed. "
                    "Remove it from the file; native conversation history and watermark batch "
                    "compaction replaced the shifting full/summary window."
                )

    agent = config.get("agent")
    if isinstance(agent, dict):
        _check_block(agent.get("context_engine"), "agent")
    agent_types = config.get("agent_types")
    if isinstance(agent_types, dict):
        for agent_type, override in agent_types.items():
            if not isinstance(override, dict):
                continue
            nested_agent = override.get("agent") if isinstance(override.get("agent"), dict) else override
            _check_block(nested_agent.get("context_engine"), f"agent_types.{agent_type}")


def drop_retired_thread_window_keys(config: dict[str, Any]) -> tuple[str, ...]:
    """Strip only the retired thread_window keys in place without altering active defaults."""

    removed: list[str] = []

    def _drop_block(context_engine: Any, prefix: str) -> None:
        if not isinstance(context_engine, dict):
            return
        tw = context_engine.get("thread_window")
        if not isinstance(tw, dict):
            return
        for key in RETIRED_THREAD_WINDOW_KEYS:
            if key in tw:
                tw.pop(key, None)
                removed.append(f"{prefix}.context_engine.thread_window.{key}")
        if not tw:
            context_engine.pop("thread_window", None)

    agent = config.get("agent")
    if isinstance(agent, dict):
        _drop_block(agent.get("context_engine"), "agent")
        if isinstance(agent.get("context_engine"), dict) and not agent["context_engine"]:
            agent.pop("context_engine", None)
    agent_types = config.get("agent_types")
    if isinstance(agent_types, dict):
        for agent_type, override in agent_types.items():
            if not isinstance(override, dict):
                continue
            nested = override.get("agent")
            if isinstance(nested, dict):
                _drop_block(nested.get("context_engine"), f"agent_types.{agent_type}.agent")
                if isinstance(nested.get("context_engine"), dict) and not nested["context_engine"]:
                    nested.pop("context_engine", None)
                if not nested:
                    override.pop("agent", None)
            _drop_block(override.get("context_engine"), f"agent_types.{agent_type}")
            if isinstance(override.get("context_engine"), dict) and not override["context_engine"]:
                override.pop("context_engine", None)
    return tuple(removed)


def _drop_sqlite_vector_block(
    storage: Any,
    *,
    prefix: str,
    removed: list[str],
    prune_empty_sqlite: bool = False,
) -> bool:
    if not isinstance(storage, dict):
        return False
    sqlite_cfg = storage.get("sqlite")
    if not isinstance(sqlite_cfg, dict) or "vector" not in sqlite_cfg:
        return False
    cleaned = dict(sqlite_cfg)
    cleaned.pop("vector", None)
    if prune_empty_sqlite and not cleaned:
        storage.pop("sqlite", None)
    else:
        storage["sqlite"] = cleaned
    dotted = f"{prefix}.sqlite.vector"
    removed.append(dotted)
    _LOGGER.info(
        "Removed retired SQLite vector setting after retiring legacy memory graph. "
        "event=config_retired_setting_removed setting=%s",
        dotted,
    )
    return True


def drop_retired_memory_graph_and_sqlite_vector_settings(
    config: dict[str, Any],
) -> tuple[str, ...]:
    """Drop retired memory_graph_enabled and storage.sqlite.vector settings in place."""

    removed: list[str] = []

    agent = config.get("agent")
    if isinstance(agent, dict) and RETIRED_MEMORY_GRAPH_AGENT_KEY in agent:
        cleaned_agent = dict(agent)
        cleaned_agent.pop(RETIRED_MEMORY_GRAPH_AGENT_KEY, None)
        config["agent"] = cleaned_agent
        dotted = f"agent.{RETIRED_MEMORY_GRAPH_AGENT_KEY}"
        removed.append(dotted)
        _LOGGER.info(
            "Removed retired memory-graph setting. event=config_retired_setting_removed setting=%s",
            dotted,
        )

    agent_types = config.get("agent_types")
    if isinstance(agent_types, dict):
        cleaned_types = dict(agent_types)
        agent_types_changed = False
        for agent_type, override in list(cleaned_types.items()):
            if not isinstance(override, dict):
                continue
            cleaned_override = dict(override)
            override_changed = False
            if RETIRED_MEMORY_GRAPH_AGENT_KEY in cleaned_override:
                cleaned_override.pop(RETIRED_MEMORY_GRAPH_AGENT_KEY, None)
                override_changed = True
                dotted = f"agent_types.{agent_type}.{RETIRED_MEMORY_GRAPH_AGENT_KEY}"
                removed.append(dotted)
                _LOGGER.info(
                    "Removed retired memory-graph setting. event=config_retired_setting_removed setting=%s",
                    dotted,
                )
            nested_agent = cleaned_override.get("agent")
            if isinstance(nested_agent, dict) and RETIRED_MEMORY_GRAPH_AGENT_KEY in nested_agent:
                cleaned_nested = dict(nested_agent)
                cleaned_nested.pop(RETIRED_MEMORY_GRAPH_AGENT_KEY, None)
                override_changed = True
                if cleaned_nested:
                    cleaned_override["agent"] = cleaned_nested
                else:
                    cleaned_override.pop("agent", None)
                dotted = f"agent_types.{agent_type}.agent.{RETIRED_MEMORY_GRAPH_AGENT_KEY}"
                removed.append(dotted)
                _LOGGER.info(
                    "Removed retired memory-graph setting. event=config_retired_setting_removed setting=%s",
                    dotted,
                )
            nested_storage = cleaned_override.get("storage")
            if isinstance(nested_storage, dict):
                cleaned_nested_storage = dict(nested_storage)
                if _drop_sqlite_vector_block(
                    cleaned_nested_storage,
                    prefix=f"agent_types.{agent_type}.storage",
                    removed=removed,
                    prune_empty_sqlite=True,
                ):
                    override_changed = True
                    if cleaned_nested_storage:
                        cleaned_override["storage"] = cleaned_nested_storage
                    else:
                        cleaned_override.pop("storage", None)
            if override_changed:
                agent_types_changed = True
                if cleaned_override:
                    cleaned_types[agent_type] = cleaned_override
                else:
                    cleaned_types.pop(agent_type, None)
        if agent_types_changed:
            if cleaned_types:
                config["agent_types"] = cleaned_types
            else:
                config.pop("agent_types", None)

    storage = config.get("storage")
    if isinstance(storage, dict):
        cleaned_storage = dict(storage)
        _drop_sqlite_vector_block(cleaned_storage, prefix="storage", removed=removed)
        config["storage"] = cleaned_storage

    state = config.get("state")
    if isinstance(state, dict) and isinstance(state.get("storage"), dict):
        cleaned_state = dict(state)
        cleaned_state_storage = dict(state["storage"])
        _drop_sqlite_vector_block(cleaned_state_storage, prefix="state.storage", removed=removed)
        cleaned_state["storage"] = cleaned_state_storage
        config["state"] = cleaned_state

    return tuple(removed)


def is_retired_memory_graph_or_sqlite_vector_setting_path(path: tuple[str, ...]) -> bool:
    """Return True if a dotted setting path names a retired memory-graph or sqlite-vector key."""

    if path in RETIRED_MEMORY_GRAPH_SETTINGS:
        return True
    if (
        len(path) == 3
        and path[0] == "agent_types"
        and path[2] == RETIRED_MEMORY_GRAPH_AGENT_KEY
    ):
        return True
    if (
        len(path) == 4
        and path[0] == "agent_types"
        and path[2] == "agent"
        and path[3] == RETIRED_MEMORY_GRAPH_AGENT_KEY
    ):
        return True
    if (
        len(path) >= 5
        and path[0] == "agent_types"
        and path[2:5] == ("storage", "sqlite", "vector")
    ):
        return True
    return any(path[: len(prefix)] == prefix for prefix in RETIRED_SQLITE_VECTOR_PATHS)


def refuse_retired_memory_graph_and_sqlite_vector_settings(config: Any) -> None:
    """Fail closed when current-schema configs still declare retired memory-graph or sqlite-vector keys."""

    if not isinstance(config, dict):
        return

    agent = config.get("agent")
    if isinstance(agent, dict) and RETIRED_MEMORY_GRAPH_AGENT_KEY in agent:
        raise ValueError(
            f"agent.{RETIRED_MEMORY_GRAPH_AGENT_KEY} has been removed. "
            "Remove it from the file; the legacy memory graph subsystem has been retired."
        )

    agent_types = config.get("agent_types")
    if isinstance(agent_types, dict):
        for agent_type, override in agent_types.items():
            if not isinstance(override, dict):
                continue
            if RETIRED_MEMORY_GRAPH_AGENT_KEY in override:
                raise ValueError(
                    f"agent_types.{agent_type}.{RETIRED_MEMORY_GRAPH_AGENT_KEY} has been removed. "
                    "Remove it from the file; the legacy memory graph subsystem has been retired."
                )
            nested_agent = override.get("agent")
            if isinstance(nested_agent, dict) and RETIRED_MEMORY_GRAPH_AGENT_KEY in nested_agent:
                raise ValueError(
                    f"agent_types.{agent_type}.agent.{RETIRED_MEMORY_GRAPH_AGENT_KEY} has been removed. "
                    "Remove it from the file; the legacy memory graph subsystem has been retired."
                )
            nested_storage = override.get("storage")
            if isinstance(nested_storage, dict):
                nested_sqlite = nested_storage.get("sqlite")
                if isinstance(nested_sqlite, dict) and "vector" in nested_sqlite:
                    raise ValueError(
                        f"agent_types.{agent_type}.storage.sqlite.vector has been removed. "
                        "Remove it from the file; sqlite-vec vector indexing has been retired."
                    )

    storage = config.get("storage")
    if isinstance(storage, dict):
        sqlite_cfg = storage.get("sqlite")
        if isinstance(sqlite_cfg, dict) and "vector" in sqlite_cfg:
            raise ValueError(
                "storage.sqlite.vector has been removed. "
                "Remove it from the file; sqlite-vec vector indexing has been retired."
            )

    state = config.get("state")
    if isinstance(state, dict):
        state_storage = state.get("storage")
        if isinstance(state_storage, dict):
            state_sqlite = state_storage.get("sqlite")
            if isinstance(state_sqlite, dict) and "vector" in state_sqlite:
                raise ValueError(
                    "state.storage.sqlite.vector has been removed. "
                    "Remove it from the file; sqlite-vec vector indexing has been retired."
                )
