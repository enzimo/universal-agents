"""Stable schedule behavior and delivery identity, independent of runtime custody.

``execution_digest`` is saved with a scheduled worker's policy and compared at
every admission: a schedule whose task, owner, target or delivery changed
outside an authorized path stops until its owner confirms the change.

Run notes (``schedule_memory``, policy included) are not part of it. A run
writes them itself (``notify_user`` and ``record_scheduled_run`` create the
notes on a schedule's first notification or recorded run), and they grant
nothing, so counting them made schedules block their own next run (found
2026-10-04). The approval fingerprint (``schedule_management``) already left
them out for the same reason.

Paths that change a schedule with the authority a re-save needs (the owner's
own request, a person's approval, trusted runtime code) call
``follow_authorized_change`` so the saved policy moves with the schedule.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
from custom_messages.contracts.schedule_worker_v1 import (
    EXECUTION_JSON_MAX_CHARS,
    EXECUTION_SCALAR_PREVIEW_LIMIT,
    EXECUTION_TEXT_PREVIEW_LIMIT,
    ScheduleExecutionChangesV1,
    ScheduleExecutionRecordV1,
    ScheduleWorkerBindingV1,
    worker_digest,
)
from runtime_settings.schedule_repair_guidance import (
    SCHEDULE_EXECUTION_CHANGED,
    SCHEDULE_LAUNCH_INTENT_CHANGED,
)

logger = logging.getLogger(__name__)

# Blocks whose cause is gone once the saved policy matches the schedule again.
_EXECUTION_CHANGE_REASONS = frozenset(
    {SCHEDULE_EXECUTION_CHANGED, SCHEDULE_LAUNCH_INTENT_CHANGED}
)
_DELIVERY_KEYS = ("gateway_instance_name", "delivery_ref", "delivery_mode")


def _canonical_task_payload(task: Any) -> dict[str, Any]:
    """Serialize ``Task`` for execution identity with v0.10.0 canonicalization.

    PR #411 added ``Task.referenced_conversations`` with ``default_factory=list``.
    ``model_dump(mode="json", exclude_none=True)`` emitted
    ``"referenced_conversations": []`` for every schedule, changing pre-PR-#411
    digests on upgrade. Omit empty ``referenced_conversations`` so pre-PR-#411
    schedules retain their exact v0.10.0 digest while any non-empty
    ``referenced_conversations`` remains hashed.
    """
    dumped = task.model_dump(mode="json", exclude_none=True)
    if not dumped.get("referenced_conversations"):
        dumped.pop("referenced_conversations", None)
    return dumped


def execution_identity_payload(schedule: Any, definition_digest: str = "") -> dict[str, Any]:
    """Canonical payload hashed by ``execution_digest`` and snapshotted for diffs."""
    meta = schedule.payload_meta
    gateway = getattr(meta, "gateway_context", None)
    delivery = {key: getattr(gateway, key, None) for key in _DELIVERY_KEYS}
    return {
        "schedule_id": schedule.schedule_id,
        "owner": owner_canonical_user_id_for_schedule(schedule),
        "team": schedule.claim_team_id,
        "type": schedule.claim_named_agent_type,
        "agent": schedule.claim_agent_id,
        "definition": definition_digest,
        "task": _canonical_task_payload(schedule.payload),
        "delivery": delivery,
        "response_route": getattr(
            schedule.payload_header, "response_routing_key", None
        ),
    }


def execution_digest(schedule: Any, definition_digest: str = "") -> str:
    """Changing behavior, ownership or target invalidates schedule-bound access.

    ``definition_digest`` is the binding's saved definition value (see
    schedule_definition_identity.schedule_definition_digest). Cadence, claim
    leases, run counts, run notes and launcher tuning do not change the job's
    authority. Payload ids are retained so replacing the task is a new scope.
    """
    return worker_digest(execution_identity_payload(schedule, definition_digest))


def pr411_empty_referenced_conversations_digest(
    schedule: Any, definition_digest: str = ""
) -> str | None:
    """Digest produced by unreleased main builds after PR #411 when referenced_conversations is [].

    Returns ``None`` whenever the schedule carries any non-empty
    ``referenced_conversations`` so no caller can mistakenly convert a schedule
    whose references changed. Used strictly by the one-time forward upgrade
    conversion (never by runtime admission checks). Remove when the 0.12 release
    cycle opens.
    """
    if getattr(schedule.payload, "referenced_conversations", None):
        return None
    payload = execution_identity_payload(schedule, definition_digest)
    task_with_empty_refs = {**payload["task"], "referenced_conversations": []}
    return worker_digest({**payload, "task": task_with_empty_refs})


def format_execution_text_preview(
    text: str | None,
    full_length: int | None = None,
    *,
    limit: int = EXECUTION_TEXT_PREVIEW_LIMIT,
) -> str | None:
    """Format a bounded text preview with an explicit hidden-character note."""
    if text is None:
        return None
    total = len(text) if full_length is None else max(int(full_length), len(text))
    capped_limit = max(0, int(limit))
    if total <= capped_limit and len(text) <= capped_limit:
        return text
    shown = text[:capped_limit]
    hidden = total - len(shown)
    if hidden <= 0:
        return shown
    return f"{shown}\n[{hidden} more characters not shown]"


def _bounded_scalar(value: str | None, *, limit: int = EXECUTION_SCALAR_PREVIEW_LIMIT) -> str | None:
    if value is None or len(value) <= limit:
        return value
    hidden = len(value) - limit
    return f"{value[:limit]}...[{hidden} more chars]"


def _bounded_delivery(
    delivery: dict[str, str | None] | None,
    *,
    limit: int = EXECUTION_SCALAR_PREVIEW_LIMIT,
) -> dict[str, str | None] | None:
    if delivery is None:
        return None
    return {key: _bounded_scalar(delivery.get(key), limit=limit) for key in _DELIVERY_KEYS}


def build_execution_record(
    schedule: Any,
    *,
    schedule_id: str,
    team_id: str,
    policy_revision: int,
    definition_digest: str = "",
) -> ScheduleExecutionRecordV1:
    """Capture a bounded execution-identity snapshot alongside a worker binding."""
    payload = execution_identity_payload(schedule, definition_digest)
    task_payload = payload["task"]
    raw_problem = getattr(schedule.payload, "problem_statement", None)
    problem_text = str(raw_problem) if raw_problem is not None else None
    problem_length = len(problem_text) if problem_text is not None else 0
    return ScheduleExecutionRecordV1(
        schedule_id=schedule_id,
        team_id=team_id,
        policy_revision=policy_revision,
        execution_digest=worker_digest(payload),
        owner=payload["owner"],
        team=payload["team"],
        agent_type=payload["type"],
        agent_id=payload["agent"],
        delivery={key: payload["delivery"].get(key) for key in _DELIVERY_KEYS},
        response_route=payload["response_route"],
        problem_statement=(
            problem_text[:EXECUTION_TEXT_PREVIEW_LIMIT]
            if problem_text is not None
            else None
        ),
        problem_statement_length=problem_length,
        problem_statement_digest=worker_digest(problem_text),
        task_digest=worker_digest(task_payload),
        task_field_digests={
            key: worker_digest(value) for key, value in sorted(task_payload.items())
        },
    )


def execution_changes(
    binding: ScheduleWorkerBindingV1,
    record: ScheduleExecutionRecordV1 | None,
    schedule: Any,
    *,
    withhold_prior_owner: bool = False,
) -> ScheduleExecutionChangesV1:
    """Compare a saved execution record with the current schedule for review.

    When the schedule's owner changed (or ``withhold_prior_owner`` is True),
    which fields changed and ``saved_record_available`` remain accurate while
    prior-owner private values (``owner_before``, ``problem_statement_before``
    and its length, ``delivery_before``, and ``response_route_before``) are
    withheld from the new owner.
    """
    current = build_execution_record(
        schedule,
        schedule_id=binding.schedule_id,
        team_id=binding.team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )
    requires_review = current.execution_digest != binding.execution_digest

    effective_record = record
    if effective_record is not None and effective_record.execution_digest != binding.execution_digest:
        logger.warning(
            "A scheduled worker's saved execution record does not match its binding digest; "
            "treating the saved copy as unavailable. "
            "event=schedule_worker_execution_record_digest_mismatch schedule_id=%s team_id=%s",
            binding.schedule_id,
            binding.team_id,
        )
        effective_record = None

    owner_diff = bool(
        (binding.owner_canonical_user_id != current.owner)
        or (effective_record is not None and effective_record.owner != current.owner)
    )
    hide_prior_owner = bool(withhold_prior_owner or owner_diff)

    current_problem_preview = format_execution_text_preview(
        current.problem_statement, current.problem_statement_length
    )
    current_problem_length = (
        current.problem_statement_length
        if current.problem_statement is not None
        else None
    )

    if effective_record is None:
        return ScheduleExecutionChangesV1(
            requires_review=requires_review,
            saved_record_available=False,
            owner_changed=owner_diff,
            changed_fields=("owner",) if owner_diff else (),
            problem_statement_after=current_problem_preview,
            problem_statement_length_after=current_problem_length,
            owner_after=_bounded_scalar(current.owner),
            team_after=_bounded_scalar(current.team),
            type_after=_bounded_scalar(current.agent_type),
            agent_after=_bounded_scalar(current.agent_id),
            delivery_after=_bounded_delivery(current.delivery) or {},
            response_route_after=_bounded_scalar(current.response_route),
        )

    task_keys = sorted(
        set(effective_record.task_field_digests) | set(current.task_field_digests)
    )
    task_fields_changed = tuple(
        key
        for key in task_keys
        if effective_record.task_field_digests.get(key)
        != current.task_field_digests.get(key)
    )
    task_changed = (
        effective_record.task_digest != current.task_digest
        or bool(task_fields_changed)
    )
    problem_changed = (
        effective_record.problem_statement_digest != current.problem_statement_digest
    )
    diff_beyond_preview = bool(
        problem_changed
        and effective_record.problem_statement == current.problem_statement
    )
    team_diff = effective_record.team != current.team
    type_diff = effective_record.agent_type != current.agent_type
    agent_diff = effective_record.agent_id != current.agent_id
    delivery_diff = effective_record.delivery != current.delivery
    response_route_diff = effective_record.response_route != current.response_route

    changed_fields = tuple(
        name
        for name, changed in (
            ("task", task_changed),
            ("owner", owner_diff),
            ("team", team_diff),
            ("type", type_diff),
            ("agent", agent_diff),
            ("delivery", delivery_diff),
            ("response_route", response_route_diff),
        )
        if changed
    )

    show_after_problem = problem_changed or hide_prior_owner
    return ScheduleExecutionChangesV1(
        requires_review=requires_review,
        saved_record_available=True,
        owner_changed=owner_diff,
        changed_fields=changed_fields,
        task_changed=task_changed,
        task_fields_changed=task_fields_changed,
        problem_statement_changed=problem_changed,
        problem_statement_before=(
            None
            if hide_prior_owner or not problem_changed
            else format_execution_text_preview(
                effective_record.problem_statement,
                effective_record.problem_statement_length,
            )
        ),
        problem_statement_after=(
            current_problem_preview if show_after_problem else None
        ),
        problem_statement_length_before=(
            None
            if hide_prior_owner or effective_record.problem_statement is None
            else effective_record.problem_statement_length
        ),
        problem_statement_length_after=current_problem_length,
        problem_statement_diff_beyond_preview=(
            False if hide_prior_owner else diff_beyond_preview
        ),
        owner_before=None if hide_prior_owner else _bounded_scalar(effective_record.owner),
        owner_after=_bounded_scalar(current.owner),
        team_before=_bounded_scalar(effective_record.team),
        team_after=_bounded_scalar(current.team),
        type_before=_bounded_scalar(effective_record.agent_type),
        type_after=_bounded_scalar(current.agent_type),
        agent_before=_bounded_scalar(effective_record.agent_id),
        agent_after=_bounded_scalar(current.agent_id),
        delivery_before=(
            None if hide_prior_owner else _bounded_delivery(effective_record.delivery)
        ),
        delivery_after=_bounded_delivery(current.delivery) or {},
        response_route_before=(
            None
            if hide_prior_owner
            else _bounded_scalar(effective_record.response_route)
        ),
        response_route_after=_bounded_scalar(current.response_route),
    )


def bound_execution_inspection_payload(
    inspection: dict[str, Any],
    *,
    raw_before: str | None = None,
    raw_before_length: int | None = None,
    raw_after: str | None = None,
    raw_after_length: int | None = None,
    max_json_chars: int = EXECUTION_JSON_MAX_CHARS,
) -> dict[str, Any]:
    """Ensure ``json.dumps(inspection)`` fits ``max_json_chars`` even for escaped/non-ASCII text.

    Shortens ``problem_statement_before`` / ``problem_statement_after`` via binary
    search while preserving the exact hidden-character note and setting
    ``problem_statement_diff_beyond_preview`` if shortening makes the previews
    identical.
    """
    payload = {
        **inspection,
        "changes": dict(inspection.get("changes") or {}),
    }
    if len(json.dumps(payload)) <= max_json_chars:
        return payload

    changes = payload["changes"]
    has_before = changes.get("problem_statement_before") is not None
    has_after = changes.get("problem_statement_after") is not None
    src_before = raw_before if raw_before is not None else changes.get("problem_statement_before")
    src_after = raw_after if raw_after is not None else changes.get("problem_statement_after")
    len_before = (
        raw_before_length
        if raw_before_length is not None
        else changes.get("problem_statement_length_before")
    )
    len_after = (
        raw_after_length
        if raw_after_length is not None
        else changes.get("problem_statement_length_after")
    )

    def _apply_preview_limit(limit: int) -> dict[str, Any]:
        updated_changes = dict(changes)
        if has_before:
            updated_changes["problem_statement_before"] = format_execution_text_preview(
                src_before, len_before, limit=limit
            )
        if has_after:
            updated_changes["problem_statement_after"] = format_execution_text_preview(
                src_after, len_after, limit=limit
            )
        if updated_changes.get("problem_statement_changed") and has_before and has_after:
            before_slice = (src_before or "")[:limit]
            after_slice = (src_after or "")[:limit]
            if before_slice == after_slice:
                updated_changes["problem_statement_diff_beyond_preview"] = True
        return {**payload, "changes": updated_changes}

    if has_before or has_after:
        hi = max(len(src_before or ""), len(src_after or ""), EXECUTION_TEXT_PREVIEW_LIMIT)
        lo = 0
        best = _apply_preview_limit(0)
        if len(json.dumps(best)) <= max_json_chars:
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = _apply_preview_limit(mid)
                if len(json.dumps(candidate)) <= max_json_chars:
                    best = candidate
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best
        payload = best

    # Defensive fallback if pathological multi-byte scalars still exceed the wire bound.
    scalar_limit = EXECUTION_SCALAR_PREVIEW_LIMIT // 2
    while len(json.dumps(payload)) > max_json_chars and scalar_limit >= 16:
        shrunk = dict(payload["changes"])
        for key in (
            "owner_before",
            "owner_after",
            "team_before",
            "team_after",
            "type_before",
            "type_after",
            "agent_before",
            "agent_after",
            "response_route_before",
            "response_route_after",
        ):
            if isinstance(shrunk.get(key), str):
                shrunk[key] = _bounded_scalar(shrunk[key], limit=scalar_limit)
        for key in ("delivery_before", "delivery_after"):
            if isinstance(shrunk.get(key), dict):
                shrunk[key] = _bounded_delivery(shrunk[key], limit=scalar_limit)
        payload = {**payload, "changes": shrunk}
        scalar_limit //= 2
    return payload


def convert_pr411_binding(
    worker_records: Any,
    binding: ScheduleWorkerBindingV1 | None,
    schedule: Any,
) -> bool:
    """One-time forward conversion for a binding saved on unreleased main after PR #411.

    Rewrites the binding's ``execution_digest`` from the PR #411 empty-list
    digest to the canonical v0.10.0 digest via compare-and-set
    ``rebind_execution``, only when ``schedule.payload.referenced_conversations``
    is empty and the owner is unchanged. Runtime admission never calls this; it
    checks only the canonical digest. Remove when the 0.12 release cycle opens.
    """
    if binding is None or schedule is None:
        return False
    pr411_digest = pr411_empty_referenced_conversations_digest(
        schedule, binding.definition_digest
    )
    if pr411_digest is None or binding.execution_digest != pr411_digest:
        return False
    canonical = execution_digest(schedule, binding.definition_digest)
    if canonical == pr411_digest:
        return False
    owner = owner_canonical_user_id_for_schedule(schedule)
    if not owner or owner != binding.owner_canonical_user_id:
        return False
    record = build_execution_record(
        schedule,
        schedule_id=binding.schedule_id,
        team_id=binding.team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )
    moved = worker_records.rebind_execution(
        binding.schedule_id,
        binding.team_id,
        expected_digest=pr411_digest,
        new_digest=canonical,
        owner_id=owner,
        clear_reasons=_EXECUTION_CHANGE_REASONS,
        execution_record=record,
    )
    if moved:
        logger.info(
            "Converted a scheduled worker binding saved with empty referenced_conversations "
            "to the canonical execution digest. event=schedule_worker_pr411_digest_converted "
            "schedule_id=%s team_id=%s policy_revision=%s",
            binding.schedule_id,
            binding.team_id,
            binding.revision,
        )
    return bool(moved)


@dataclass(frozen=True, slots=True)
class Pr411ConversionPassResult:
    """Outcome of one startup PR #411 forward-conversion pass for a team."""

    converted: int = 0
    pending: int = 0
    failed: int = 0
    retry_schedule_ids: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return self.pending == 0 and self.failed == 0


def convert_pr411_empty_referenced_conversations_pass(
    schedule_store: Any,
    team_id: str,
    *,
    schedule_ids: set[str] | None = None,
    logged_failures: set[str] | None = None,
) -> Pr411ConversionPassResult:
    """Run one forward-conversion pass for PR #411 empty-referenced_conversations bindings.

    Applies any expired pending retargets first so queued retargets do not hide
    a PR #411 binding, defers bindings still behind an active claim
    (``pending > 0``), and isolates per-binding errors (``failed > 0``) so the
    caller retries only the unresolved ``retry_schedule_ids`` on subsequent
    ticks until a clean pass completes. Passing ``logged_failures`` logs a full
    traceback only the first time a given binding fails. Remove when the 0.12
    cycle opens.
    """
    if not team_id:
        return Pr411ConversionPassResult()
    worker_records = schedule_store.worker_records
    target_ids = (
        [binding.schedule_id for binding in worker_records.list_bindings(team_id)]
        if schedule_ids is None
        else sorted(schedule_ids)
    )
    converted = 0
    pending = 0
    failed = 0
    retry_ids: list[str] = []
    for schedule_id in target_ids:
        try:
            worker_records.apply_pending(schedule_id, team_id)
            if worker_records.get_pending_schedule(schedule_id, team_id) is not None:
                pending += 1
                retry_ids.append(schedule_id)
                continue
            current_binding = worker_records.get_binding(
                schedule_id, team_id=team_id
            )
            if current_binding is None:
                if logged_failures is not None:
                    logged_failures.discard(schedule_id)
                continue
            schedule = schedule_store.get_scheduled_message(schedule_id)
            if convert_pr411_binding(worker_records, current_binding, schedule):
                converted += 1
            if logged_failures is not None:
                logged_failures.discard(schedule_id)
        except Exception:
            failed += 1
            retry_ids.append(schedule_id)
            if logged_failures is None or schedule_id not in logged_failures:
                logger.exception(
                    "Could not convert a scheduled worker binding from the PR #411 digest. "
                    "event=schedule_worker_pr411_digest_conversion_failed schedule_id=%s team_id=%s",
                    schedule_id,
                    team_id,
                )
                if logged_failures is not None:
                    logged_failures.add(schedule_id)
            else:
                logger.debug(
                    "Still could not convert a scheduled worker binding from the PR #411 digest. "
                    "event=schedule_worker_pr411_digest_conversion_retry_failed schedule_id=%s team_id=%s",
                    schedule_id,
                    team_id,
                )
    return Pr411ConversionPassResult(
        converted=converted,
        pending=pending,
        failed=failed,
        retry_schedule_ids=tuple(retry_ids),
    )


def backfill_execution_record(
    worker_records: Any,
    binding: ScheduleWorkerBindingV1 | None,
    schedule: Any,
) -> ScheduleExecutionRecordV1 | None:
    """Persist a missing execution snapshot only when the schedule matches the binding."""
    if binding is None or schedule is None:
        return None
    stored: ScheduleExecutionRecordV1 | None = worker_records.get_execution_record(
        binding.schedule_id, binding.team_id
    )
    if stored is not None and stored.execution_digest == binding.execution_digest:
        return stored
    if execution_digest(schedule, binding.definition_digest) != binding.execution_digest:
        return stored
    record = build_execution_record(
        schedule,
        schedule_id=binding.schedule_id,
        team_id=binding.team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )
    if worker_records.save_execution_record(record):
        logger.info(
            "Backfilled scheduled worker execution record. "
            "event=schedule_worker_execution_record_backfilled schedule_id=%s team_id=%s policy_revision=%s",
            binding.schedule_id,
            binding.team_id,
            binding.revision,
        )
        return record
    return stored


def follow_authorized_change(
    worker_records: Any,
    team_id: str,
    before: Any,
    after: Any,
    *,
    source: str,
) -> bool:
    """Move a schedule's saved worker policy along with an authorized change.

    ``before`` and ``after`` are the schedule as stored just before and after
    the change. Only a policy that matched ``before`` moves (compare-and-set),
    and only when the owner is unchanged: a new owner is a different person's
    work and keeps the review block. Returns True when the policy moved.
    """
    if after is None:
        return False
    binding = worker_records.get_binding(before.schedule_id, team_id=team_id)
    if binding is None:
        return False
    old = execution_digest(before, binding.definition_digest)
    new = execution_digest(after, binding.definition_digest)
    if old == new:
        return False
    owner = owner_canonical_user_id_for_schedule(after)
    if not owner or owner != owner_canonical_user_id_for_schedule(before):
        logger.warning(
            "A schedule's owner changed, so its worker policy was not moved along and "
            "the schedule waits for review. event=schedule_worker_policy_not_followed "
            "schedule_id=%s source=%s reason=owner_changed",
            before.schedule_id,
            source,
        )
        return False
    record = build_execution_record(
        after,
        schedule_id=before.schedule_id,
        team_id=team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )
    moved = worker_records.rebind_execution(
        before.schedule_id,
        team_id,
        expected_digest=old,
        new_digest=new,
        owner_id=owner,
        clear_reasons=_EXECUTION_CHANGE_REASONS,
        execution_record=record,
    )
    if moved:
        logger.info(
            "Moved a scheduled worker's policy along with an authorized schedule change. "
            "event=schedule_worker_policy_followed schedule_id=%s source=%s",
            before.schedule_id,
            source,
        )
    else:
        logger.warning(
            "A schedule changed but its worker policy was already out of date or was "
            "changed meanwhile, so it was left for review. "
            "event=schedule_worker_policy_not_followed schedule_id=%s source=%s "
            "reason=policy_not_current",
            before.schedule_id,
            source,
        )
    return bool(moved)
