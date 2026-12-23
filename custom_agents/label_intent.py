"""Label-based intent resolution and commit-before-show label allocation (11A.5, A3, C02, C09).

Model-facing tools and action handlers resolve short work-ledger labels (``T1``, ``S2``,
``Q1``, ``A1``, ``R1``, ``T1.S2``) strictly inside the verified person's ``LedgerVisibilityScope``
via ``WorkLedger.resolve_label``, reject raw NATS subjects and chat IDs, and allocate ``S``/``Q``
labels idempotently keyed by the durable outbox ``action_id`` before publishing (commit-before-show, C09).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Mapping, Optional

from custom_agents._coordination_ports import WorkLedgerHandle
from custom_agents._ports import WORK_LEDGER_FACTORY_PORT
from storage.work_ledger_sql import WorkLedgerLabelRow
from storage.work_ledger_types import LabelResolutionError, LedgerVisibilityScope, parse_label_ref

_LOGGER = logging.getLogger(__name__)

LABEL_KIND_TASK = "task"

_FORBIDDEN_TRANSPORT_RE = re.compile(
    r"^(?:"
    r"(?:work|svc|ua1|edge|team|agent)\.[A-Za-z0-9_.*>-]+"
    r"|(?:chat|telegram|slack|discord|whatsapp|edge):[^\s]+"
    r")$",
    re.IGNORECASE,
)


class LabelIntentError(ValueError):
    """Raised when a model-supplied target reference cannot be resolved in scope."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        valid_labels: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.valid_labels = valid_labels


def is_forbidden_raw_transport_id(raw_ref: str) -> bool:
    """Return True if ``raw_ref`` looks like a raw NATS subject or raw chat/edge transport ID."""

    cleaned = str(raw_ref or "").strip()
    if not cleaned:
        return False
    return bool(_FORBIDDEN_TRANSPORT_RE.match(cleaned))


def work_ledger_for_agent(agent: Any) -> Optional[WorkLedgerHandle]:
    """Return a ``WorkLedger`` facade for ``agent`` when runtime storage is available."""

    tm = getattr(agent, "task_manager", None)
    store = getattr(tm, "runtime_state_store", None)
    team_id = getattr(agent, "team_id", None)
    agent_id = getattr(agent, "id", None)
    if (
        store is None
        or not hasattr(store, "apply_work_ledger_changes")
        or not isinstance(team_id, str)
        or not team_id.strip()
        or not isinstance(agent_id, str)
        or not agent_id.strip()
    ):
        return None
    return WORK_LEDGER_FACTORY_PORT.require().create_work_ledger(
        repository=store,
        team_id=team_id.strip(),
        owner_agent_id=agent_id.strip(),
        logger=(getattr(agent, "logger", None) or _LOGGER),
    )


def visibility_scope_for_agent(
    agent: Any,
    *,
    task_id: Optional[str] = None,
) -> Optional[LedgerVisibilityScope]:
    """Build a fail-closed ``LedgerVisibilityScope`` from verified turn identity (F4, F9)."""

    from ua_kernel.ports.identity import IdentityRejected
    from custom_agents.access_runtime import verified_person_id
    from custom_agents._ports import TURN_CONTEXT_PORT

    try:
        person_id = verified_person_id(agent)
    except IdentityRejected as exc:
        _LOGGER.warning(
            "Verified person identity rejected while building label visibility scope; failing closed. "
            "event=work_ledger_label_identity_rejected agent_id=%s error=%s",
            getattr(agent, "id", None),
            exc,
        )
        person_id = None
    raw_tid = str(task_id or TURN_CONTEXT_PORT.require().bound_task_id() or "").strip() or None
    if not person_id and not raw_tid:
        return None
    resolved_tid = raw_tid
    ledger = work_ledger_for_agent(agent)
    if resolved_tid and ledger is not None:
        owner_tid = ledger.resolve_owner_task_id(resolved_tid)
        if owner_tid:
            resolved_tid = owner_tid
    root_tid = resolved_tid
    tm = getattr(agent, "task_manager", None)
    if resolved_tid and tm is not None:
        ops_coord = getattr(tm, "runtime_operations_coordinator", None)
        if ops_coord is None:
            _LOGGER.warning(
                "TaskManager is missing runtime_operations_coordinator while resolving label visibility scope; using task_id. "
                "event=label_intent_missing_runtime_operations_coordinator task_id=%s",
                resolved_tid,
            )
        else:
            try:
                candidate = ops_coord.resolve_root_task_id(resolved_tid)
                if isinstance(candidate, str) and candidate.strip():
                    root_tid = candidate.strip()
            except Exception as exc:
                _LOGGER.warning(
                    "Falling back to task_id as root_task_id while resolving label visibility scope. "
                    "event=work_ledger_root_task_resolve_failed task_id=%s error=%s",
                    resolved_tid,
                    exc,
                )
    if root_tid and ledger is not None:
        owner_row = ledger.get_task(resolved_tid) if resolved_tid else None
        if owner_row is not None and owner_row.root_task_id:
            root_tid = owner_row.root_task_id
    return LedgerVisibilityScope(
        verified_person_ref=person_id,
        is_team_lead=bool(getattr(agent, "is_team_lead", False)),
        current_task_id=resolved_tid,
        current_root_task_id=root_tid,
    )


def resolve_target_reference(
    agent: Any,
    raw_ref: str,
    *,
    expected_kind: str,
    current_task_id: Optional[str] = None,
    require_open: bool = True,
    require_own_request: bool = False,
    allow_raw_record_id: bool = True,
) -> str:
    """Resolve a model-supplied short label (or allowed record ID) to its underlying record ID.

    Always rejects raw NATS subjects (``work.*``, ``svc.*``) and raw chat IDs (``chat:*``,
    ``telegram:*``, ``slack:*``, ``edge:*``). Short labels (``T/S/Q/A/R`` and ``T.S/T.Q/T.A/T.R``)
    are resolved strictly inside ``visibility_scope_for_agent(agent)``.
    """

    from custom_agents._ports import TURN_CONTEXT_PORT

    cleaned = str(raw_ref or "").strip()
    if not cleaned:
        raise LabelIntentError("empty_reference", "Provide a target work label or ID.")

    ledger = work_ledger_for_agent(agent)
    effective_tid = str(current_task_id or TURN_CONTEXT_PORT.require().bound_task_id() or "").strip() or None
    scope = visibility_scope_for_agent(agent, task_id=effective_tid)

    if is_forbidden_raw_transport_id(cleaned):
        valid = (
            tuple(
                ledger.valid_open_labels(
                    scope=scope,
                    expected_kind=expected_kind,
                    own_request_only=require_own_request,
                )
            )
            if ledger is not None and scope is not None
            else ()
        )
        hint = f" Valid open labels: {', '.join(valid)}." if valid else ""
        raise LabelIntentError(
            "raw_transport_id_forbidden",
            f"Raw NATS subjects and chat IDs are not valid targets ({cleaned!r}). "
            f"Use a short work ledger label (T/S/Q/A/R) instead.{hint}",
            valid_labels=valid,
        )

    parsed = parse_label_ref(cleaned)
    if parsed is None:
        if allow_raw_record_id:
            if require_own_request and scope is not None:
                active_root = scope.current_root_task_id or scope.current_task_id
                if active_root:
                    in_active_request = cleaned == active_root
                    if not in_active_request and ledger is not None:
                        if expected_kind == LABEL_KIND_TASK:
                            t_row = ledger.get_task(cleaned)
                            in_active_request = t_row is not None and t_row.root_task_id == active_root
                        else:
                            l_row = ledger.get_label_by_record_id(
                                label_kind=expected_kind,
                                record_id=cleaned,
                                task_id=None,
                            )
                            if l_row is not None:
                                owner_row = ledger.get_task(l_row.task_id)
                                in_active_request = (
                                    owner_row is not None and owner_row.root_task_id == active_root
                                )
                    if not in_active_request:
                        valid = (
                            tuple(
                                ledger.valid_open_labels(
                                    scope=scope,
                                    expected_kind=expected_kind,
                                    own_request_only=True,
                                )
                            )
                            if ledger is not None
                            else ()
                        )
                        hint = f" Valid open labels: {', '.join(valid)}." if valid else ""
                        raise LabelIntentError(
                            "out_of_scope_request",
                            f"Reference {cleaned!r} does not belong to the active request.{hint}",
                            valid_labels=valid,
                        )
            return cleaned
        valid = (
            tuple(
                ledger.valid_open_labels(
                    scope=scope,
                    expected_kind=expected_kind,
                    own_request_only=require_own_request,
                )
            )
            if ledger is not None and scope is not None
            else ()
        )
        hint = f" Valid open labels: {', '.join(valid)}." if valid else ""
        raise LabelIntentError(
            "unknown_label",
            f"Reference {cleaned!r} is not a recognized work ledger label.{hint}",
            valid_labels=valid,
        )

    if ledger is None or scope is None:
        raise LabelIntentError(
            "unknown_label",
            f"Work ledger is unavailable for resolving label {cleaned!r}.",
        )

    try:
        resolved = ledger.resolve_label(
            cleaned,
            scope=scope,
            expected_kind=expected_kind,
            require_open=require_open,
            require_own_request=require_own_request,
        )
    except LabelResolutionError as exc:
        raise LabelIntentError(
            exc.code,
            str(exc),
            valid_labels=tuple(exc.valid_open_labels),
        ) from exc
    return resolved.record_id


def allocate_action_label_idempotent(
    agent: Any,
    *,
    task_id: str,
    label_kind: str,
    record_id: str,
    idempotency_key: str,
    summary: str = "",
    metadata: Optional[Mapping[str, Any]] = None,
    durable: bool = True,
) -> Optional[WorkLedgerLabelRow]:
    """Commit-before-show idempotent label allocation keyed by outbox ``action_id`` (C09)."""

    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        return None
    cleaned_tid = str(task_id or "").strip()
    cleaned_rid = str(record_id or "").strip()
    cleaned_key = str(idempotency_key or "").strip()
    if not cleaned_tid or not cleaned_rid or not cleaned_key:
        return None

    if ledger.get_task(cleaned_tid) is None:
        tm = getattr(agent, "task_manager", None)
        root_tid = cleaned_tid
        person_ref: Optional[str] = None
        if tm is not None:
            ops_coord = getattr(tm, "runtime_operations_coordinator", None)
            if ops_coord is None:
                _LOGGER.warning(
                    "TaskManager is missing runtime_operations_coordinator during action label allocation; using task_id. "
                    "event=label_intent_missing_runtime_operations_coordinator task_id=%s",
                    cleaned_tid,
                )
            else:
                try:
                    resolved = ops_coord.resolve_root_task_id(cleaned_tid)
                    if isinstance(resolved, str) and resolved.strip():
                        root_tid = resolved.strip()
                except Exception as exc:
                    _LOGGER.warning(
                        "Falling back to task_id as root_task_id during action label allocation. "
                        "event=work_ledger_root_task_resolve_failed task_id=%s error=%s",
                        cleaned_tid,
                        exc,
                    )
            get_info = getattr(tm, "get_task_info", None)
            if callable(get_info):
                try:
                    info = get_info(cleaned_tid)
                    owner = getattr(info, "owner_person_id", None) if info is not None else None
                    if isinstance(owner, str) and owner.strip():
                        person_ref = owner.strip()
                except Exception as exc:
                    _LOGGER.warning(
                        "Failed to read task owner while registering task for action label allocation. "
                        "event=work_ledger_task_owner_lookup_failed task_id=%s error=%s",
                        cleaned_tid,
                        exc,
                    )
        ledger.register_task(
            task_id=cleaned_tid,
            root_task_id=root_tid,
            person_ref=person_ref,
            durable=durable,
        )

    return ledger.allocate_label(
        task_id=cleaned_tid,
        label_kind=label_kind,
        record_id=cleaned_rid,
        idempotency_key=cleaned_key,
        summary=summary[:200],
        metadata=metadata,
        durable=durable,
    )


__all__ = [
    "LABEL_KIND_TASK",
    "LabelIntentError",
    "allocate_action_label_idempotent",
    "is_forbidden_raw_transport_id",
    "resolve_target_reference",
    "visibility_scope_for_agent",
    "work_ledger_for_agent",
]
