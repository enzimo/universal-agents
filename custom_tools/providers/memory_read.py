"""Read-only pinned memory fact lookup available to every agent (catalog tool ``fn:memory_read``).

Hydrated memory sections show one compact line per fact (and a short summary
for long facts). Any agent — team lead, workers, and system maintenance agents
such as ``MemReviewAgent`` — calls ``read_memory_facts`` to inspect full fact
text, dates, tags, public metadata, current summary, and ``record_digest`` for
specific ``memory_id`` values.

Personal memory (``usermem``) is scoped strictly to the task's verified person
from its signed context (``custom_tools.providers._user_scope``); tasks without
a verified person receive a structured refusal. Team memory (``coremem``) is
scoped to the agent's team.
"""

from __future__ import annotations

import json
import logging
from typing import Any, List, Literal

from strands import tool

from custom_agents.memory_plugins.config import (
    memory_bank_settings,
    normalize_memory_config,
)
from custom_agents.pinned_memory_runtime import PINNED_MEMORY_BANKS
from custom_tools.provider_contract import ToolProvider
from custom_tools.providers._user_scope import (
    _pinned_memory_context_for_agent,
    _pinned_memory_scope_denial_payload,
    _pinned_memory_service_for_agent,
    _private_user_scope,
)
from custom_tools.runtime_context import get_agent_ref
from custom_tools.tool_results import failed
from storage.pinned_memory_repository import USERMEM_BANK, PinnedMemoryInputError

logger = logging.getLogger(__name__)

MemoryBank = Literal["coremem", "usermem"]
MAX_READ_MEMORY_FACT_IDS = 100


def _memory_read_error(error_code: str, message: str) -> dict[str, Any]:
    return failed({"ok": False, "error_code": error_code, "message": message, "error": message})


def _refuse(
    reason: str,
    message: str,
    *,
    bank: Any,
    agent: Any = None,
    error_code: str | None = None,
) -> dict[str, Any]:
    logger.warning(
        "Refused read_memory_facts request. event=read_memory_facts_refused "
        "reason=%s bank=%s agent_id=%s team_id=%s",
        reason,
        bank,
        getattr(agent, "id", None),
        getattr(agent, "team_id", None),
    )
    return _memory_read_error(error_code or reason, message)


def _normalize_memory_ids(memory_ids: Any) -> tuple[list[int] | None, str | None]:
    if not isinstance(memory_ids, (list, tuple)):
        return None, "read_memory_facts requires memory_ids as a non-empty list of positive integers."
    if not memory_ids:
        return None, "read_memory_facts requires at least one memory_id."
    if len(memory_ids) > MAX_READ_MEMORY_FACT_IDS:
        return None, f"read_memory_facts accepts at most {MAX_READ_MEMORY_FACT_IDS} memory_ids per call."
    normalized: list[int] = []
    seen: set[int] = set()
    for raw_id in memory_ids:
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
            return None, f"memory_ids must contain positive integers, not {raw_id!r}."
        if raw_id not in seen:
            seen.add(raw_id)
            normalized.append(raw_id)
    return normalized, None


def _bank_read_disabled_reason(agent: Any, bank: str) -> tuple[str, str] | None:
    raw_config = dict(getattr(agent, "memory_config", None) or {})
    normalized = normalize_memory_config(raw_config)
    bank_cfg = memory_bank_settings(normalized, bank)
    if not bool(bank_cfg.get("enabled", True)):
        return (
            "memory_bank_disabled",
            f"Reading {bank} is disabled for this agent (agent.memory.{bank}.enabled is false).",
        )
    if not bool(bank_cfg.get("hydrate_into_context", True)):
        return (
            "memory_bank_not_hydrated",
            f"Reading {bank} is disabled for this agent (agent.memory.{bank}.hydrate_into_context is false).",
        )
    return None


@tool
def read_memory_facts(
    bank: MemoryBank,
    memory_ids: List[int],
) -> str | dict[str, Any]:
    """Read the full text, dates, tags, metadata, summary, and record_digest of specific pinned memory facts.

    Use this tool when a compact memory line in your prompt is marked
    `[summary]` or when you need a fact's tags, public metadata, exact
    timestamps, or `record_digest`. Unknown or expired IDs are reported per
    ID in `not_found` alongside any found facts.

    Args:
        bank: `coremem` for the team's facts, or `usermem` for the facts of
            the verified person this task works for.
        memory_ids: Non-empty list of positive numeric fact IDs to look up
            (up to 100 per call).
    """

    agent = get_agent_ref()
    if agent is None:
        return _refuse("agent_ref_missing", "Agent reference not set", bank=bank)
    if bank not in PINNED_MEMORY_BANKS:
        allowed = " or ".join(sorted(PINNED_MEMORY_BANKS))
        return _refuse(
            "invalid_bank",
            f"read_memory_facts takes bank {allowed}, not {bank!r}.",
            bank=bank,
            agent=agent,
            error_code="invalid_input",
        )
    normalized_ids, id_error = _normalize_memory_ids(memory_ids)
    if id_error is not None or normalized_ids is None:
        return _refuse(
            "invalid_memory_ids",
            id_error or "Invalid memory_ids.",
            bank=bank,
            agent=agent,
            error_code="invalid_input",
        )
    disabled = _bank_read_disabled_reason(agent, bank)
    if disabled is not None:
        reason, message = disabled
        return _refuse(reason, message, bank=bank, agent=agent)
    person = ""
    if bank == USERMEM_BANK:
        resolved, denial = _private_user_scope(agent, resource_name="User memory")
        if denial is not None:
            payload = _pinned_memory_scope_denial_payload(denial)
            return _refuse(payload["error_code"], payload["message"], bank=bank, agent=agent)
        person = resolved or ""
    try:
        result = _pinned_memory_service_for_agent(agent).read_facts(
            bank=bank,
            context=_pinned_memory_context_for_agent(agent, canonical_user_id=person),
            memory_ids=normalized_ids,
        )
        return json.dumps(result, default=str)
    except PinnedMemoryInputError as exc:
        return _refuse("invalid_input", str(exc), bank=bank, agent=agent)
    except Exception as exc:  # noqa: BLE001 - the model gets the reason and may try again
        logger.error(
            "Failed read_memory_facts request. event=read_memory_facts_failed "
            "error_type=%s bank=%s agent_id=%s team_id=%s",
            type(exc).__name__,
            bank,
            getattr(agent, "id", None),
            getattr(agent, "team_id", None),
            exc_info=True,
        )
        return _memory_read_error("pinned_memory_error", str(exc))


PROVIDER = ToolProvider("memory_read", (read_memory_facts,))

__all__ = ["MAX_READ_MEMORY_FACT_IDS", "PROVIDER", "read_memory_facts"]
