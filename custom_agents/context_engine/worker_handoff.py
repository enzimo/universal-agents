"""Deterministic assembly, rendering, and taint propagation for WorkerHandoffPacketV1.

Assembles a bounded (~300-900 tokens) ``WorkerHandoffPacketV1`` strictly from
authoritative parent stores (``WorkLedger``, ``ObjectiveRepository``,
``PlanRepository``, ``ArtifactRepository``, pure-Python git workspace state,
and durable ``task_provenance_taint``) with fail-closed ownership checks,
credential redaction, structural fencing, and monotonic taint propagation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import logging
from pathlib import Path
from typing import Any, Optional

from custom_agents.context_engine._git_workspace import (
    discover_repo_root,
    is_within_roots,
    read_git_head,
    resolve_git_dirs,
)
from custom_agents.context_engine.context_profile import normalize_domain_profile
from custom_agents.token_estimation import estimate_tokens
from custom_agents.turn_provenance import (
    neutralize_fence_tags,
    peek_unpersisted_taint,
    record_durable_task_taint,
)
from custom_agents.turn_work_notes import redact_coding_text
from custom_agents.verified_sender import sanitize_single_line_metadata
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handoff_v1 import (
    HandoffArtifactHandleV1,
    HandoffDomainProfile,
    HandoffInheritedTaintV1,
    HandoffWorkspaceAnchorV1,
    MAX_HANDOFF_ARTIFACTS,
    MAX_HANDOFF_CLARIFICATIONS,
    MAX_HANDOFF_CLARIFICATION_CHARS,
    MAX_HANDOFF_CONTRACT_CHARS,
    MAX_HANDOFF_NON_GOALS,
    MAX_HANDOFF_NON_GOAL_CHARS,
    MAX_HANDOFF_REJECTED_APPROACHES,
    MAX_HANDOFF_REJECTED_CHARS,
    MAX_HANDOFF_TAINT_SOURCES,
    WORKER_HANDOFF_FENCE_TAG,
    WORKER_HANDOFF_PACKET_MAX_TOKENS,
    WorkerHandoffPacketV1,
    is_valid_handoff_record_id,
)
from storage.artifact_repository import (
    NON_TRANSFERABLE_OFFLOAD_ARTIFACT_KINDS,
    STATE_ACTIVE,
)
from storage.work_ledger_sql import (
    LABEL_KIND_ATTACHMENT,
    LABEL_KIND_QUESTION,
    LABEL_KIND_SUBTASK,
)
from ua_kernel.instance_layout import WorkspaceScope
from ua_kernel.redaction import redact_text

_LOGGER = logging.getLogger(__name__)

_PERMIT_BINDING_PREFIXES: tuple[str, ...] = (
    "schedule_permit:",
    "schedule_unvouched_permit:",
    "schedule_owner_permit:",
)
# Only terminal negative states count as rejected approaches (waiting/blocked steps are NOT rejected).
_REJECTED_STATES: frozenset[str] = frozenset({"failed", "cancelled", "abandoned", "dropped"})
# Only explicitly answered questions count as resolved clarifications (closed/expired had no answer).
_ANSWERED_QUESTION_STATES: frozenset[str] = frozenset({"answered"})

_CONTRACT_INTENT_MAX_CHARS = 320
_CONTRACT_OBJECTIVE_MAX_CHARS = 220
_CONTRACT_CONSTRAINTS_MAX_CHARS = 220
_CONTRACT_PLAN_MAX_CHARS = 140
_CONTRACT_ASSIGNMENT_MAX_CHARS = 320


class WorkerHandoffAssemblyError(RuntimeError):
    """Raised when authoritative lineage or WorkLedger intent cannot be read for a handoff packet."""


def _clean_text(value: Any, *, max_chars: int = 240) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    redacted = redact_coding_text(redact_text(raw))
    neutralized = neutralize_fence_tags(redacted)
    return sanitize_single_line_metadata(neutralized, fallback="", max_chars=max_chars)


_MAX_RELATIVE_PATH_CHARS = 240


def _safe_relative_path(raw_path: Optional[str], *, scope: Optional[WorkspaceScope]) -> Optional[str]:
    cleaned = str(raw_path or "").strip()
    if not cleaned or "\x00" in cleaned or "\\" in cleaned:
        return None
    p = Path(cleaned)
    if p.is_absolute():
        if scope is None:
            return None
        try:
            if not is_within_roots(p, scope.roots):
                return None
            candidate = str(p.resolve().relative_to(scope.home.resolve()))
        except ValueError:
            candidate = p.name
        except OSError:
            return None
    else:
        if ".." in p.parts:
            return None
        candidate = cleaned
    if not candidate or len(candidate) > _MAX_RELATIVE_PATH_CHARS:
        return None
    return candidate


def _is_permit_binding(value: str) -> bool:
    return any(value.startswith(prefix) for prefix in _PERMIT_BINDING_PREFIXES)


def _extract_token_root_task_id(meta: Any) -> Optional[str]:
    gw = getattr(meta, "gateway_context", None) if meta is not None else None
    token = getattr(gw, "task_context", None) if gw is not None else None
    bound = getattr(token, "bound_to", None) if token is not None else None
    bound_type = str(getattr(bound, "type", "") or "").strip()
    bound_id = str(getattr(bound, "id", "") or "").strip()
    if bound_type == "root_task" and bound_id and not _is_permit_binding(bound_id):
        return bound_id
    return None


def resolve_delegation_lineage(
    *,
    parent_task_info: Any = None,
    parent_task_id: Optional[str] = None,
    task: Any = None,
    meta: Any = None,
    task_manager: Any = None,
    fail_on_resolver_error: bool = True,
) -> tuple[str, str]:
    """Single source of truth for ``(root_task_id, parent_task_id)`` across packet assembly and wire dispatch.

    Resolution priority:
    1. Signed authority token ``bound_to.id`` (when ``bound_to.type == 'root_task'`` and not a standing permit).
    2. ``parent_task_info.protocol1_root_task_id`` (looking up ``parent_task_info`` from ``task_manager`` when needed).
    3. ``parent_task_info.task.worker_handoff_packet.root_task_id`` (nested worker delegation without a person token).
    4. ``task_manager.runtime_operations_coordinator.resolve_root_task_id(parent_task_id)``.
    5. ``parent_task_id`` itself (or ``task.task_id`` when top-level).
    """

    parent_task = getattr(parent_task_info, "task", None) if parent_task_info is not None else None
    resolved_parent_id = (
        str(parent_task_id or "").strip()
        or str(getattr(parent_task, "task_id", "") or "").strip()
        or str(getattr(task, "parent_task_id", "") or "").strip()
    )
    fallback_task_id = str(getattr(task, "task_id", "") or "").strip()
    if not resolved_parent_id and not fallback_task_id:
        raise ValueError("resolve_delegation_lineage requires parent_task_info, parent_task_id, or task.")

    if parent_task_info is None and resolved_parent_id and task_manager is not None:
        get_info_fn = getattr(task_manager, "get_task_info", None)
        if callable(get_info_fn):
            try:
                parent_task_info = get_info_fn(resolved_parent_id)
                parent_task = getattr(parent_task_info, "task", None) if parent_task_info is not None else None
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning(
                    "Failed to look up parent task info while resolving delegation lineage. "
                    "event=delegation_lineage_parent_lookup_failed parent_task_id=%s error=%s",
                    resolved_parent_id,
                    exc,
                )
                if fail_on_resolver_error:
                    raise WorkerHandoffAssemblyError(
                        f"Failed to look up parent task {resolved_parent_id} for delegation lineage: {exc}"
                    ) from exc

    parent_anchor = resolved_parent_id or fallback_task_id

    for candidate_meta in (meta, getattr(parent_task_info, "meta", None) if parent_task_info is not None else None):
        token_root = _extract_token_root_task_id(candidate_meta)
        if token_root:
            return token_root, parent_anchor

    p1_root = str(getattr(parent_task_info, "protocol1_root_task_id", "") or "").strip()
    if p1_root:
        return p1_root, parent_anchor

    for candidate_task in (parent_task, task):
        pkt = getattr(candidate_task, "worker_handoff_packet", None) if candidate_task is not None else None
        packet_root = str(getattr(pkt, "root_task_id", "") or "").strip() if pkt is not None else ""
        if packet_root:
            return packet_root, parent_anchor

    if task_manager is not None and resolved_parent_id:
        ops = getattr(task_manager, "runtime_operations_coordinator", None)
        resolve_fn = getattr(ops, "resolve_root_task_id", None) if ops is not None else None
        if callable(resolve_fn):
            try:
                resolved = str(resolve_fn(resolved_parent_id) or "").strip()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning(
                    "Failed to resolve root_task_id via runtime_operations_coordinator. "
                    "event=delegation_lineage_resolution_failed parent_task_id=%s error=%s",
                    resolved_parent_id,
                    exc,
                )
                if fail_on_resolver_error:
                    raise WorkerHandoffAssemblyError(
                        f"Failed to resolve root_task_id for parent task {resolved_parent_id}: {exc}"
                    ) from exc
                resolved = ""
            if resolved:
                return resolved, parent_anchor

    return parent_anchor, parent_anchor


def _append_unique(target: list[str], seen: set[str], text: str, *, limit: int) -> None:
    if not text or text in seen or len(target) >= limit:
        return
    seen.add(text)
    target.append(text)


def _merge_artifact_handle(
    ordered: dict[str, HandoffArtifactHandleV1],
    handle: HandoffArtifactHandleV1,
    *,
    limit: int = MAX_HANDOFF_ARTIFACTS,
) -> None:
    """Insert a new artifact handle up to ``limit``, or merge richer fields into an existing handle."""

    existing = ordered.get(handle.artifact_id)
    if existing is not None:
        ordered[handle.artifact_id] = HandoffArtifactHandleV1(
            artifact_id=existing.artifact_id,
            label=existing.label or handle.label,
            storage_path=existing.storage_path or handle.storage_path,
            media_type=existing.media_type or handle.media_type,
            sha256=existing.sha256 or handle.sha256,
            summary=existing.summary or handle.summary,
        )
        return
    if len(ordered) >= limit:
        return
    ordered[handle.artifact_id] = handle


def _validated_artifact_id(raw_id: Any, *, source: str, task_id: str, logger: logging.Logger) -> Optional[str]:
    clean = str(raw_id or "").strip()
    if not clean:
        return None
    if not is_valid_handoff_record_id(clean):
        logger.warning(
            "Skipped artifact handle whose artifact_id does not satisfy the wire record_id pattern. "
            "event=worker_handoff_artifact_id_skipped source=%s task_id=%s artifact_id=%r",
            source,
            task_id,
            clean[:80],
        )
        return None
    return clean


def _label_recency_key(label_row: Any) -> tuple[str, int, int]:
    return (
        str(getattr(label_row, "updated_at", "") or ""),
        int(getattr(label_row, "last_event_seq", 0) or 0),
        int(getattr(label_row, "label_number", 0) or 0),
    )


def _extract_subtask_failure_detail(meta_map: Mapping[str, Any], label_row: Any) -> str:
    """Read failure detail using the exact metadata keys written by WorkLedger handlers."""

    missing = _clean_text(meta_map.get("result_missing"), max_chars=MAX_HANDOFF_REJECTED_CHARS)
    if missing:
        return missing
    for key in ("failure_summary", "reason"):
        val = _clean_text(meta_map.get(key), max_chars=MAX_HANDOFF_REJECTED_CHARS)
        if val:
            return val
    raw_ans = meta_map.get("result_answer")
    if isinstance(raw_ans, Mapping):
        ans_text = _clean_text(raw_ans.get("text") or raw_ans.get("summary"), max_chars=MAX_HANDOFF_REJECTED_CHARS)
        if ans_text:
            return ans_text
    elif isinstance(raw_ans, str):
        ans_text = _clean_text(raw_ans, max_chars=MAX_HANDOFF_REJECTED_CHARS)
        if ans_text:
            return ans_text
    return _clean_text(getattr(label_row, "summary", ""), max_chars=MAX_HANDOFF_REJECTED_CHARS)


def _extract_ledger_attachment_handle(
    label_row: Any,
    *,
    scope: Optional[WorkspaceScope],
    task_id: str,
    logger: logging.Logger,
) -> Optional[HandoffArtifactHandleV1]:
    rec_id = _validated_artifact_id(
        getattr(label_row, "record_id", None),
        source="work_ledger",
        task_id=task_id,
        logger=logger,
    )
    if rec_id is None:
        return None
    meta = getattr(label_row, "metadata", None)
    meta_map = meta if isinstance(meta, Mapping) else {}
    wire_att = meta_map.get("wire_attachment")
    wire_map = wire_att if isinstance(wire_att, Mapping) else {}
    wire_blob = wire_map.get("blob")
    blob_map = wire_blob if isinstance(wire_blob, Mapping) else {}

    short_label = _clean_text(getattr(label_row, "label", None) or meta_map.get("kind"), max_chars=64) or None
    storage_path = _safe_relative_path(meta_map.get("storage_path") or meta_map.get("path"), scope=scope)
    media_type = (
        _clean_text(
            blob_map.get("media_type") or meta_map.get("content_type") or meta_map.get("media_type"),
            max_chars=100,
        )
        or None
    )
    sha256 = _clean_text(blob_map.get("sha256") or meta_map.get("sha256"), max_chars=128) or None
    summary = (
        _clean_text(
            meta_map.get("filename")
            or blob_map.get("name")
            or getattr(label_row, "summary", ""),
            max_chars=160,
        )
        or None
    )
    return HandoffArtifactHandleV1(
        artifact_id=rec_id,
        label=short_label,
        storage_path=storage_path,
        media_type=media_type,
        sha256=sha256,
        summary=summary,
    )


def _read_ledger_task_with_retry(
    get_task_fn: Callable[[str], Any],
    task_id: str,
    *,
    logger: logging.Logger,
) -> Any:
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            return get_task_fn(task_id)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == 0:
                continue
    logger.warning(
        "Failed to read WorkLedger intent row after retry; aborting handoff packet assembly. "
        "event=worker_handoff_ledger_intent_read_failed store=work_ledger task_id=%s error=%s",
        task_id,
        last_exc,
    )
    raise WorkerHandoffAssemblyError(
        f"Failed to read WorkLedger task row for {task_id}: {last_exc}"
    ) from last_exc


def _resolve_question_answer_text(meta_map: Mapping[str, Any]) -> str:
    """Resolve human-readable answer text for an answered Q<n> label.

    Uses explicit ``answer_text``/``answer``/``resolution`` when present, and resolves
    ``selected_choice_ids`` to their stored ``purpose_payload.choices`` labels; returns
    empty string when choice IDs cannot all be mapped to human-readable labels.
    """

    direct = _clean_text(
        meta_map.get("answer_text") or meta_map.get("answer") or meta_map.get("resolution"),
        max_chars=135,
    )
    raw_choice_ids = meta_map.get("selected_choice_ids")
    choice_labels: list[str] = []
    if isinstance(raw_choice_ids, Sequence) and not isinstance(raw_choice_ids, (str, bytes)):
        ids = [str(cid).strip() for cid in raw_choice_ids if str(cid or "").strip()]
        if ids:
            purpose_payload = meta_map.get("purpose_payload")
            raw_choices = purpose_payload.get("choices") if isinstance(purpose_payload, Mapping) else None
            label_by_id: dict[str, str] = {}
            if isinstance(raw_choices, Sequence):
                for entry in raw_choices:
                    if not isinstance(entry, Mapping):
                        continue
                    cid = str(entry.get("choice_id") or "").strip()
                    lbl = _clean_text(entry.get("label"), max_chars=80)
                    if cid and lbl:
                        label_by_id[cid] = lbl
            resolved_all = True
            for cid in ids:
                mapped = label_by_id.get(cid)
                if not mapped:
                    resolved_all = False
                    break
                if mapped not in choice_labels:
                    choice_labels.append(mapped)
            if not resolved_all:
                choice_labels = []
    choices_text = _clean_text(", ".join(choice_labels), max_chars=135) if choice_labels else ""
    if direct and choices_text and choices_text.lower() not in direct.lower():
        return _clean_text(f"{choices_text} ({direct})", max_chars=135)
    return direct or choices_text


def _collect_ledger_fields(
    work_ledger: Any,
    *,
    task_ids: Sequence[str],
    clarifications: list[str],
    seen_clarifications: set[str],
    rejected: list[str],
    seen_rejected: set[str],
    scope: Optional[WorkspaceScope],
    logger: logging.Logger,
) -> tuple[int, Optional[str], list[HandoffArtifactHandleV1]]:
    """Read authoritative intent, answered Q<n>, rejected S<n>, and newest A<n> handles from WorkLedger."""

    if work_ledger is None:
        return 0, None, []
    max_intent_version = 0
    best_intent_text: Optional[str] = None
    get_task_fn = getattr(work_ledger, "get_task", None)
    list_labels_fn = getattr(work_ledger, "list_labels", None)

    all_labels: list[tuple[str, Any]] = []
    for tid in task_ids:
        if callable(get_task_fn):
            row = _read_ledger_task_with_retry(get_task_fn, tid, logger=logger)
            if row is not None:
                ver = max(0, int(getattr(row, "intent_version", 0) or 0))
                text = _clean_text(getattr(row, "intent_text", None), max_chars=480)
                if text and (ver > max_intent_version or (ver == max_intent_version and not best_intent_text)):
                    max_intent_version = ver
                    best_intent_text = text

        if not callable(list_labels_fn):
            continue
        try:
            labels = list(list_labels_fn(task_id=tid, open_only=False) or ())
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to list WorkLedger labels while assembling worker handoff packet. "
                "event=worker_handoff_store_read_failed store=work_ledger_labels task_id=%s error=%s",
                tid,
                exc,
            )
            labels = []
        for label_row in labels:
            all_labels.append((tid, label_row))

    # Process newest labels first so later corrections, failures, and attachments survive caps.
    all_labels.sort(key=lambda pair: _label_recency_key(pair[1]), reverse=True)

    ledger_artifacts: list[HandoffArtifactHandleV1] = []
    for tid, label_row in all_labels:
        kind = str(getattr(label_row, "label_kind", "") or "").strip()
        state = str(getattr(label_row, "state", "") or "").strip().lower()
        meta = getattr(label_row, "metadata", None)
        meta_map = meta if isinstance(meta, Mapping) else {}
        short_label = str(getattr(label_row, "label", "") or "").strip()

        if kind == LABEL_KIND_QUESTION and state in _ANSWERED_QUESTION_STATES:
            # Skip colleague peer questions answered by this worker's own model so they are
            # never presented to child workers as person- or lead-given clarifications.
            if meta_map.get("trusted_peer_question") is True:
                continue
            q_text = _clean_text(
                meta_map.get("text") or meta_map.get("question_text") or getattr(label_row, "summary", ""),
                max_chars=95,
            )
            a_text = _resolve_question_answer_text(meta_map)
            # Never list a question as resolved unless BOTH the question and its actual answer are present.
            if q_text and a_text:
                entry = f"{q_text} -> {a_text}"
                _append_unique(
                    clarifications,
                    seen_clarifications,
                    entry[:MAX_HANDOFF_CLARIFICATION_CHARS],
                    limit=MAX_HANDOFF_CLARIFICATIONS,
                )
        elif kind == LABEL_KIND_SUBTASK and state in _REJECTED_STATES:
            detail = _extract_subtask_failure_detail(meta_map, label_row)
            if detail:
                prefix = f"{short_label} ({state}): " if short_label else f"({state}): "
                _append_unique(
                    rejected,
                    seen_rejected,
                    (prefix + detail)[:MAX_HANDOFF_REJECTED_CHARS],
                    limit=MAX_HANDOFF_REJECTED_APPROACHES,
                )
        elif kind == LABEL_KIND_ATTACHMENT:
            handle = _extract_ledger_attachment_handle(label_row, scope=scope, task_id=tid, logger=logger)
            if handle is not None:
                ledger_artifacts.append(handle)

    if best_intent_text is None:
        max_intent_version = 0
    return max_intent_version, best_intent_text, ledger_artifacts


def _load_authorized_objective(
    objective_repository: Any,
    *,
    objective_id: Optional[str],
    from_parent_packet: bool,
    team_id: Optional[str],
    owner_agent_id: Optional[str],
    verified_person: Optional[str],
    task_id: str,
    logger: logging.Logger,
) -> tuple[Optional[Any], Optional[str], bool]:
    """Load an ObjectiveRecord with fail-closed owner and team verification.

    Never returns an unverified ``objective_id``. When ``objective_repository`` is absent,
    preserves ``objective_id`` ONLY if it came from an already-verified ``parent_handoff_packet``.
    Returns ``(objective_record, authorized_objective_id, ownership_refused)``.
    """

    clean_obj_id = str(objective_id or "").strip()
    if not clean_obj_id:
        return None, None, False
    if not is_valid_handoff_record_id(clean_obj_id):
        logger.warning(
            "Skipped objective_id for worker handoff packet because it does not match record_id pattern. "
            "event=worker_handoff_objective_id_invalid task_id=%s objective_id=%r",
            task_id,
            clean_obj_id[:80],
        )
        return None, None, False

    if objective_repository is None:
        if from_parent_packet:
            return None, clean_obj_id, False
        logger.warning(
            "Omitted unverified objective_id from worker handoff packet because no ObjectiveRepository is available. "
            "event=worker_handoff_objective_unverified task_id=%s objective_id=%s",
            task_id,
            clean_obj_id,
        )
        return None, None, False

    clean_person = str(verified_person or "").strip() or None
    clean_team = str(team_id or "").strip() or None
    clean_owner_agent = str(owner_agent_id or "").strip() or None
    obj = None
    try:
        if clean_person and clean_team and callable(getattr(objective_repository, "get_objective_for_user", None)):
            obj = objective_repository.get_objective_for_user(
                clean_obj_id,
                owner_canonical_user_id=clean_person,
                team_id=clean_team,
            )
            if obj is None and clean_owner_agent and callable(getattr(objective_repository, "get_objective", None)):
                candidate = objective_repository.get_objective(
                    clean_obj_id,
                    owner_agent_id=clean_owner_agent,
                )
                if candidate is not None:
                    cand_owner = str(getattr(candidate, "owner_canonical_user_id", None) or "").strip() or None
                    if cand_owner is None:
                        obj = candidate
                    else:
                        logger.warning(
                            "Refused ObjectiveRecord for worker handoff packet due to owner mismatch. "
                            "event=worker_handoff_objective_ownership_refused task_id=%s objective_id=%s person_id=%s",
                            task_id,
                            clean_obj_id,
                            clean_person,
                        )
                        return None, None, True
        elif clean_owner_agent and callable(getattr(objective_repository, "get_objective", None)):
            candidate = objective_repository.get_objective(
                clean_obj_id,
                owner_agent_id=clean_owner_agent,
            )
            if candidate is not None:
                cand_owner = str(getattr(candidate, "owner_canonical_user_id", None) or "").strip() or None
                if cand_owner is not None and cand_owner != clean_person:
                    logger.warning(
                        "Refused person-owned ObjectiveRecord for ownerless or foreign worker handoff packet. "
                        "event=worker_handoff_objective_ownership_refused task_id=%s objective_id=%s",
                        task_id,
                        clean_obj_id,
                    )
                    return None, None, True
                obj = candidate
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to load ObjectiveRecord for worker handoff packet; omitting objective fields. "
            "event=worker_handoff_objective_load_failed store=objective_repository task_id=%s objective_id=%s error=%s",
            task_id,
            clean_obj_id,
            exc,
        )
        return None, None, False

    if obj is None:
        if from_parent_packet:
            logger.info(
                "Preserved already-verified objective_id from parent/prior handoff packet because no local ObjectiveRecord was found. "
                "event=worker_handoff_objective_preserved_from_packet task_id=%s objective_id=%s",
                task_id,
                clean_obj_id,
            )
            return None, clean_obj_id, False
        logger.warning(
            "Omitted unverified objective_id from worker handoff packet because no matching authorized ObjectiveRecord was found. "
            "event=worker_handoff_objective_not_found task_id=%s objective_id=%s",
            task_id,
            clean_obj_id,
        )
        return None, None, False

    obj_team = str(getattr(obj, "team_id", None) or "").strip() or None
    if clean_team and obj_team and obj_team != clean_team:
        logger.warning(
            "Refused ObjectiveRecord for worker handoff packet due to team mismatch. "
            "event=worker_handoff_objective_ownership_refused task_id=%s objective_id=%s expected_team=%s actual_team=%s",
            task_id,
            clean_obj_id,
            clean_team,
            obj_team,
        )
        return None, None, True

    return obj, clean_obj_id, False


def _load_authorized_plan(
    plan_repository: Any,
    *,
    objective: Optional[Any],
    root_task_id: str,
    parent_task_id: str,
    team_id: Optional[str],
    owner_agent_id: Optional[str],
    objective_refused: bool,
    logger: logging.Logger,
) -> Optional[Any]:
    if plan_repository is None or objective_refused:
        return None
    plan_owner = str(getattr(objective, "owner_agent_id", None) or owner_agent_id or "").strip()
    if not plan_owner:
        return None
    plan = None
    try:
        current_plan_id = str(getattr(objective, "current_plan_id", None) or "").strip() if objective is not None else ""
        if current_plan_id and callable(getattr(plan_repository, "get_plan", None)):
            plan = plan_repository.get_plan(current_plan_id, owner_agent_id=plan_owner)
        if plan is None and callable(getattr(plan_repository, "get_plan_by_root_task", None)):
            plan = plan_repository.get_plan_by_root_task(root_task_id, owner_agent_id=plan_owner)
        if plan is None and parent_task_id != root_task_id and callable(getattr(plan_repository, "get_plan_by_task", None)):
            plan = plan_repository.get_plan_by_task(parent_task_id, owner_agent_id=plan_owner)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to load PlanRecord while assembling worker handoff packet; omitting plan fields. "
            "event=worker_handoff_store_read_failed store=plan_repository task_id=%s error=%s",
            parent_task_id,
            exc,
        )
        return None

    if plan is None:
        return None
    plan_team = str(getattr(plan, "team_id", None) or "").strip() or None
    clean_team = str(team_id or "").strip() or None
    if clean_team and plan_team and plan_team != clean_team:
        return None
    return plan


def _collect_inherited_taint(
    *,
    conversation_store: Any,
    task_ids: Sequence[str],
    parent_handoff_packet: Optional[WorkerHandoffPacketV1],
    prior_handoff_packet: Optional[WorkerHandoffPacketV1],
    prior_inherited_taint: Optional[HandoffInheritedTaintV1],
    logger: logging.Logger,
) -> HandoffInheritedTaintV1:
    tainted = False
    sources: set[str] = set()

    for prior in (
        getattr(parent_handoff_packet, "inherited_taint", None),
        getattr(prior_handoff_packet, "inherited_taint", None),
        prior_inherited_taint,
    ):
        if prior is not None and bool(getattr(prior, "external_content_tainted", False)):
            tainted = True
            for src in getattr(prior, "taint_sources", ()) or ():
                cleaned = _clean_text(src, max_chars=120)
                if cleaned:
                    sources.add(cleaned)

    latched = peek_unpersisted_taint(task_ids)
    if latched:
        tainted = True
        for src in latched:
            cleaned = _clean_text(src, max_chars=120)
            if cleaned:
                sources.add(cleaned)

    if conversation_store is not None and task_ids:
        batch_getter = getattr(conversation_store, "get_tasks_provenance_taint", None)
        single_getter = getattr(conversation_store, "get_task_provenance_taint", None)
        try:
            rows_by_id: Mapping[str, Mapping[str, Any]] = {}
            if callable(batch_getter):
                rows_by_id = batch_getter(list(task_ids)) or {}
            elif callable(single_getter):
                collected: dict[str, Mapping[str, Any]] = {}
                for tid in task_ids:
                    row = single_getter(tid)
                    if isinstance(row, Mapping):
                        collected[tid] = row
                rows_by_id = collected
            for row in rows_by_id.values():
                if isinstance(row, Mapping) and bool(row.get("external_content_tainted")):
                    tainted = True
                    for src in row.get("taint_sources") or ():
                        cleaned = _clean_text(src, max_chars=120)
                        if cleaned:
                            sources.add(cleaned)
        except Exception as exc:  # noqa: BLE001 - fail closed on taint read error
            tainted = True
            sources.add("parent_taint_read_failed")
            logger.warning(
                "Failed to read parent durable taint for worker handoff packet; failing closed to tainted. "
                "event=worker_handoff_taint_read_failed store=conversation_store task_ids=%s error=%s",
                ",".join(task_ids),
                exc,
            )

    if tainted and not sources:
        sources.add("inherited_parent_taint")
    return HandoffInheritedTaintV1(
        external_content_tainted=tainted,
        taint_sources=tuple(sorted(sources)[:MAX_HANDOFF_TAINT_SOURCES]) if tainted else (),
    )


def _extract_subtask_attachment_handle(
    att: Any,
    *,
    scope: Optional[WorkspaceScope],
    task_id: str,
    logger: logging.Logger,
) -> Optional[HandoffArtifactHandleV1]:
    aid = _validated_artifact_id(
        getattr(att, "attachment_id", None),
        source="subtask_attachments",
        task_id=task_id,
        logger=logger,
    )
    if aid is None:
        return None
    blob_ref_fn = getattr(att, "blob_ref", None)
    blob_ref = blob_ref_fn() if callable(blob_ref_fn) else None
    blob_map = blob_ref if isinstance(blob_ref, Mapping) else {}
    media_type = (
        _clean_text(
            getattr(att, "content_type", None)
            or blob_map.get("media_type")
            or getattr(att, "mime_type", None),
            max_chars=100,
        )
        or None
    )
    sha256 = _clean_text(getattr(att, "sha256", None) or blob_map.get("sha256"), max_chars=128) or None
    summary = (
        _clean_text(
            getattr(att, "caption", None) or getattr(att, "filename", None) or blob_map.get("name"),
            max_chars=160,
        )
        or None
    )
    kind = _clean_text(getattr(att, "kind", None), max_chars=64) or "attachment"
    return HandoffArtifactHandleV1(
        artifact_id=aid,
        label=kind,
        storage_path=_safe_relative_path(getattr(att, "storage_path", None), scope=scope),
        media_type=media_type,
        sha256=sha256,
        summary=summary,
    )


def _collect_artifact_handles(
    *,
    artifact_repository: Any,
    team_id: Optional[str],
    verified_person: Optional[str],
    task_ids: Sequence[str],
    subtask_attachments: Sequence[Any],
    ledger_artifacts: Sequence[HandoffArtifactHandleV1],
    parent_handoff_packet: Optional[WorkerHandoffPacketV1],
    prior_handoff_packet: Optional[WorkerHandoffPacketV1],
    scope: Optional[WorkspaceScope],
    logger: logging.Logger,
) -> tuple[HandoffArtifactHandleV1, ...]:
    """Assemble bounded artifact handles prioritizing delegation attachments, newest stored artifacts,
    newest ledger labels, and parent packet handles — merging metadata for duplicate IDs."""

    ordered: dict[str, HandoffArtifactHandleV1] = {}
    anchor_tid = task_ids[-1] if task_ids else "-"

    # 1. Delegation's own attachments ALWAYS enter first so older task files can never crowd them out.
    for att in subtask_attachments or ():
        handle = _extract_subtask_attachment_handle(att, scope=scope, task_id=anchor_tid, logger=logger)
        if handle is not None:
            _merge_artifact_handle(ordered, handle)

    # 2. WorkLedger A<n> labels (already sorted newest-first) rank ahead of repository rows so
    # explicit ledger attachments are never crowded out by bulk stored artifacts.
    for handle in ledger_artifacts:
        _merge_artifact_handle(ordered, handle)

    # 3. Authoritative ArtifactRepository rows (newest first across lookup task IDs), excluding
    # cross-agent offloaded tool_result/worker_response manifests in SQL so the query limit counts
    # only usable artifacts that workers can open.
    clean_team = str(team_id or "").strip()
    clean_person = str(verified_person or "").strip() or None
    excluded_kinds = tuple(sorted(NON_TRANSFERABLE_OFFLOAD_ARTIFACT_KINDS))
    if artifact_repository is not None and clean_team:
        list_fn = getattr(artifact_repository, "list_artifacts", None)
        if callable(list_fn):
            repo_rows: list[tuple[str, Any]] = []
            for tid in task_ids:
                try:
                    rows = list_fn(
                        team_id=clean_team,
                        verified_person_id=clean_person,
                        include_team_shared=True,
                        states=(STATE_ACTIVE,),
                        source_task_id=tid,
                        exclude_kinds=excluded_kinds,
                        limit=MAX_HANDOFF_ARTIFACTS * 2,
                        system_override=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to list ArtifactRepository rows while assembling worker handoff packet. "
                        "event=worker_handoff_store_read_failed store=artifact_repository task_id=%s error=%s",
                        tid,
                        exc,
                    )
                    rows = []
                for row in rows or ():
                    repo_rows.append((tid, row))
            repo_rows.sort(
                key=lambda pair: (
                    str(getattr(pair[1], "created_at_utc", "") or ""),
                    str(getattr(pair[1], "artifact_id", "") or ""),
                ),
                reverse=True,
            )
            for tid, row in repo_rows:
                row_kind = str(getattr(row, "artifact_kind", "") or "").strip().lower()
                if row_kind in NON_TRANSFERABLE_OFFLOAD_ARTIFACT_KINDS:
                    continue
                row_owner = str(getattr(row, "owner_canonical_user_id", "") or "").strip() or None
                if row_owner is not None and row_owner != clean_person:
                    continue
                aid = _validated_artifact_id(
                    getattr(row, "artifact_id", None),
                    source="artifact_repository",
                    task_id=tid,
                    logger=logger,
                )
                if aid is None:
                    continue
                meta = getattr(row, "metadata", None)
                meta_map = meta if isinstance(meta, Mapping) else {}
                _merge_artifact_handle(
                    ordered,
                    HandoffArtifactHandleV1(
                        artifact_id=aid,
                        label=_clean_text(getattr(row, "artifact_kind", None), max_chars=64) or None,
                        storage_path=_safe_relative_path(getattr(row, "storage_path", None), scope=scope),
                        media_type=_clean_text(getattr(row, "media_type", None), max_chars=100) or None,
                        sha256=_clean_text(getattr(row, "sha256", None), max_chars=128) or None,
                        summary=_clean_text(meta_map.get("summary") or meta_map.get("title"), max_chars=160) or None,
                    ),
                )

    # 4. Parent and prior handoff packet handles fill any remaining slots (or merge missing metadata).
    for fallback_packet in (parent_handoff_packet, prior_handoff_packet):
        if fallback_packet is not None:
            for handle in fallback_packet.artifact_handles:
                _merge_artifact_handle(ordered, handle)

    return tuple(list(ordered.values())[:MAX_HANDOFF_ARTIFACTS])


def _build_workspace_anchor(
    scope: Optional[WorkspaceScope],
    *,
    candidate_hints: Sequence[str] = (),
    logger: logging.Logger,
) -> Optional[HandoffWorkspaceAnchorV1]:
    if scope is None:
        return None
    repo_root = discover_repo_root(scope=scope, candidate_hints=candidate_hints)
    git_dir, common_dir, _skipped = resolve_git_dirs(
        repo_root,
        allowed_roots=scope.roots,
        logger=logger,
    )
    if git_dir is None or common_dir is None:
        return None
    branch, head_sha = read_git_head(
        git_dir=git_dir,
        common_dir=common_dir,
        allowed_roots=scope.roots,
        logger=logger,
    )
    rel_path = _safe_relative_path(str(repo_root), scope=scope) or "."
    if not (branch or head_sha or rel_path):
        return None
    return HandoffWorkspaceAnchorV1(
        repo_rel_path=_clean_text(rel_path, max_chars=240) or None,
        git_branch=_clean_text(branch, max_chars=120) or None,
        head_sha=_clean_text(head_sha, max_chars=64) or None,
    )


def _parse_contract_clauses(contract_text: str) -> dict[str, str]:
    """Split a rendered ``contract_summary`` into structured clauses (ignoring ``Assignment:``).

    Preserves ``Intent``, ``Objective``, ``Constraints``, and ``Plan`` separately so a nested
    or redispatched packet can replace only ``Intent`` with a newer ledger intent while keeping
    parent ``Objective`` and ``Constraints`` intact with their own reserved budget shares.
    """

    clauses: dict[str, str] = {}
    raw = str(contract_text or "").strip()
    if not raw:
        return clauses
    prefixes = (
        ("intent", "Intent:"),
        ("intent", "Parent contract:"),
        ("objective", "Objective:"),
        ("constraints", "Constraints:"),
        ("plan", "Plan:"),
        ("assignment", "Assignment:"),
    )
    for part in raw.split(" | "):
        stripped = part.strip()
        if not stripped:
            continue
        matched = False
        for key, prefix in prefixes:
            if stripped.startswith(prefix):
                val = stripped[len(prefix) :].strip()
                if key != "assignment" and val and key not in clauses:
                    clauses[key] = val
                matched = True
                break
        if not matched and "intent" not in clauses:
            clauses["intent"] = stripped
    return clauses


def _collect_plan_or_digest_items(
    source_obj: Any,
    *,
    clarifications: list[str],
    seen_clarifications: set[str],
    rejected: list[str],
    seen_rejected: set[str],
) -> None:
    """Append newest rejected plan items and resolved unknowns from a PlanRecord or ExecutionDigest."""

    if source_obj is None:
        return
    for item in reversed(list(getattr(source_obj, "plan_items", None) or ())):
        status_val = str(getattr(getattr(item, "status", None), "value", getattr(item, "status", "")) or "").lower()
        if status_val in _REJECTED_STATES:
            title = _clean_text(getattr(item, "title", ""), max_chars=120)
            detail = _clean_text(getattr(item, "status_detail", None) or getattr(item, "resolution_summary", None), max_chars=100)
            entry = f"{title} ({status_val}: {detail})" if detail else f"{title} ({status_val})"
            _append_unique(
                rejected,
                seen_rejected,
                entry[:MAX_HANDOFF_REJECTED_CHARS],
                limit=MAX_HANDOFF_REJECTED_APPROACHES,
            )
    for unk in reversed(list(getattr(source_obj, "unknowns", None) or ())):
        status_val = str(getattr(getattr(unk, "status", None), "value", getattr(unk, "status", "")) or "").lower()
        if status_val == "resolved":
            summ = _clean_text(getattr(unk, "summary", ""), max_chars=95)
            res = _clean_text(getattr(unk, "resolution_summary", None), max_chars=135)
            if summ and res:
                entry = f"{summ} -> {res}"
                _append_unique(
                    clarifications,
                    seen_clarifications,
                    entry[:MAX_HANDOFF_CLARIFICATION_CHARS],
                    limit=MAX_HANDOFF_CLARIFICATIONS,
                )


def _clean_clause_value(value: Any, *, max_chars: int) -> str:
    """Sanitize a single contract clause value so it never contains pipe separators."""

    cleaned = _clean_text(value, max_chars=max_chars)
    if not cleaned:
        return ""
    while " | " in cleaned:
        cleaned = cleaned.replace(" | ", " / ")
    if "|" in cleaned:
        cleaned = cleaned.replace("|", "/")
    return cleaned[:max_chars].strip()


def _select_best_intent(
    *,
    local_version: int,
    local_text: Optional[str],
    parent_packet: Optional[WorkerHandoffPacketV1],
    parent_clauses: Mapping[str, str],
    prior_packet: Optional[WorkerHandoffPacketV1],
    prior_clauses: Mapping[str, str],
) -> tuple[int, Optional[str]]:
    """Choose intent once as the highest version across local, parent, and prior (local wins ties)."""

    candidates: list[tuple[int, int, str]] = []
    if local_text:
        candidates.append((max(0, int(local_version)), 2, local_text))
    if parent_packet is not None and parent_clauses.get("intent"):
        candidates.append((max(0, int(parent_packet.intent_version or 0)), 1, parent_clauses["intent"]))
    if prior_packet is not None and prior_clauses.get("intent"):
        candidates.append((max(0, int(prior_packet.intent_version or 0)), 0, prior_clauses["intent"]))
    if candidates:
        best_ver, _rank, best_text = max(candidates, key=lambda item: (item[0], item[1]))
        return best_ver, f"Intent: {_clean_clause_value(best_text, max_chars=_CONTRACT_INTENT_MAX_CHARS)}"
    # Preserve the highest nonzero version only if a fallback packet carried objective/constraints.
    fallback_vers = [
        max(0, int(pkt.intent_version or 0))
        for pkt, cl in ((parent_packet, parent_clauses), (prior_packet, prior_clauses))
        if pkt is not None and (cl.get("objective") or cl.get("constraints"))
    ]
    return (max(fallback_vers) if fallback_vers else 0), None


def _compose_contract_summary(
    *,
    intent_clause: Optional[str],
    objective_clause: Optional[str],
    constraints_clause: Optional[str],
    plan_clause: Optional[str],
    assignment_clause: Optional[str],
) -> str:
    """Compose a bounded ``contract_summary`` giving assignment and constraints reserved shares."""

    parts: list[str] = []
    for raw_clause in (intent_clause, objective_clause, constraints_clause, plan_clause, assignment_clause):
        if raw_clause:
            parts.append(raw_clause.replace(" | ", " / ").replace("|", "/"))

    joined = " | ".join(parts)
    if not joined:
        return "Execute delegated task."
    if len(joined) <= MAX_HANDOFF_CONTRACT_CHARS:
        return joined

    # Preserve assignment and constraints first by trimming lower-priority clauses proportionally.
    budget_map: list[tuple[Optional[str], int]] = [
        (intent_clause, 260),
        (objective_clause, 180),
        (constraints_clause, 200),
        (plan_clause, 100),
        (assignment_clause, 320),
    ]
    compact: list[str] = []
    for clause, cap in budget_map:
        if not clause:
            continue
        safe_clause = clause.replace(" | ", " / ")
        if len(safe_clause) > cap:
            compact.append(safe_clause[: cap - 1].rstrip() + "…")
        else:
            compact.append(safe_clause)
    out = " | ".join(compact)
    if len(out) > MAX_HANDOFF_CONTRACT_CHARS:
        out = out[: MAX_HANDOFF_CONTRACT_CHARS - 1].rstrip() + "…"
    return out


def assemble_worker_handoff_packet(
    *,
    root_task_id: str,
    parent_task_id: str,
    instructions: str,
    domain_profile: str = "chat",
    team_id: Optional[str] = None,
    owner_agent_id: Optional[str] = None,
    verified_person: Optional[str] = None,
    objective_id: Optional[str] = None,
    parent_task: Optional[Task] = None,
    parent_handoff_packet: Optional[WorkerHandoffPacketV1] = None,
    prior_handoff_packet: Optional[WorkerHandoffPacketV1] = None,
    prior_inherited_taint: Optional[HandoffInheritedTaintV1] = None,
    resolved_intent_version: Optional[int] = None,
    resolved_intent_text: Optional[str] = None,
    work_ledger: Any = None,
    objective_repository: Any = None,
    plan_repository: Any = None,
    artifact_repository: Any = None,
    conversation_store: Any = None,
    workspace_scope: Optional[WorkspaceScope] = None,
    subtask_attachments: Sequence[Any] = (),
    logger: Optional[logging.Logger] = None,
) -> WorkerHandoffPacketV1:
    """Deterministically assemble a bounded WorkerHandoffPacketV1 from authoritative parent stores."""

    log = logger or _LOGGER
    clean_root = str(root_task_id or "").strip()
    clean_parent = str(parent_task_id or "").strip()
    if not clean_root or not clean_parent:
        raise ValueError("assemble_worker_handoff_packet requires non-empty root_task_id and parent_task_id.")

    lookup_task_ids = tuple(dict.fromkeys([clean_root, clean_parent]))
    norm_domain = normalize_domain_profile(domain_profile) or "chat"
    effective_domain: HandoffDomainProfile = norm_domain  # type: ignore[assignment]

    non_goals: list[str] = []
    seen_non_goals: set[str] = set()
    clarifications: list[str] = []
    seen_clarifications: set[str] = set()
    rejected: list[str] = []
    seen_rejected: set[str] = set()

    ledger_intent_version, ledger_intent_text, ledger_artifacts = _collect_ledger_fields(
        work_ledger,
        task_ids=lookup_task_ids,
        clarifications=clarifications,
        seen_clarifications=seen_clarifications,
        rejected=rejected,
        seen_rejected=seen_rejected,
        scope=workspace_scope,
        logger=log,
    )

    # Combine caller-resolved authoritative intent (custody -> ledger -> root problem_statement)
    # with direct ledger reads so work.intent and worker_handoff_packet always agree.
    clean_resolved_intent = _clean_text(resolved_intent_text, max_chars=480) or None
    clean_resolved_ver = (
        max(0, int(resolved_intent_version))
        if resolved_intent_version is not None and not isinstance(resolved_intent_version, bool)
        else 0
    )
    local_intent_version = ledger_intent_version
    local_intent_text = ledger_intent_text
    if clean_resolved_intent and (
        local_intent_text is None or clean_resolved_ver >= local_intent_version
    ):
        local_intent_version = clean_resolved_ver
        local_intent_text = clean_resolved_intent
    if local_intent_text is None and parent_task is not None and clean_root == clean_parent:
        root_stmt = _clean_text(getattr(parent_task, "problem_statement", None), max_chars=480)
        if root_stmt:
            local_intent_version = 0
            local_intent_text = root_stmt

    fallback_packets = tuple(pkt for pkt in (parent_handoff_packet, prior_handoff_packet) if pkt is not None)
    explicit_obj_id = str(objective_id or "").strip() or None
    verified_pkt_obj_ids = {
        str(pkt.objective_id).strip()
        for pkt in fallback_packets
        if getattr(pkt, "objective_id", None) and str(pkt.objective_id).strip()
    }
    first_pkt_obj_id = next(
        (str(pkt.objective_id).strip() for pkt in fallback_packets if getattr(pkt, "objective_id", None) and str(pkt.objective_id).strip()),
        None,
    )
    requested_obj_id = explicit_obj_id or first_pkt_obj_id
    came_from_verified_packet = bool(requested_obj_id and requested_obj_id in verified_pkt_obj_ids)

    objective, authorized_obj_id, objective_refused = _load_authorized_objective(
        objective_repository,
        objective_id=requested_obj_id,
        from_parent_packet=came_from_verified_packet,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        verified_person=verified_person,
        task_id=clean_parent,
        logger=log,
    )

    plan = _load_authorized_plan(
        plan_repository,
        objective=objective,
        root_task_id=clean_root,
        parent_task_id=clean_parent,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        objective_refused=objective_refused,
        logger=log,
    )

    parent_clauses = _parse_contract_clauses(parent_handoff_packet.contract_summary) if parent_handoff_packet is not None else {}
    prior_clauses = _parse_contract_clauses(prior_handoff_packet.contract_summary) if prior_handoff_packet is not None else {}

    intent_version, intent_clause = _select_best_intent(
        local_version=local_intent_version,
        local_text=local_intent_text,
        parent_packet=parent_handoff_packet,
        parent_clauses=parent_clauses,
        prior_packet=prior_handoff_packet,
        prior_clauses=prior_clauses,
    )

    # When ObjectiveRecord loads cleanly, treat its outcome, constraints, and non-goals as
    # authoritative (including when empty — never resurrect removed constraints/non-goals).
    # Backfill from parent/prior packets ONLY when objective could not be loaded (and was not
    # refused for ownership) AND only from packets targeting the same objective_id.
    objective_clause: Optional[str] = None
    constraints_clause: Optional[str] = None
    if objective is not None:
        outcome = _clean_clause_value(getattr(objective, "desired_outcome", None), max_chars=_CONTRACT_OBJECTIVE_MAX_CHARS)
        if outcome:
            objective_clause = f"Objective: {outcome}"
        constraints = [
            _clean_clause_value(c, max_chars=90)
            for c in (getattr(objective, "constraints", None) or ())
            if _clean_clause_value(c, max_chars=90)
        ]
        if constraints:
            joined_constraints = "; ".join(constraints[:4])
            if len(joined_constraints) > _CONTRACT_CONSTRAINTS_MAX_CHARS:
                joined_constraints = joined_constraints[: _CONTRACT_CONSTRAINTS_MAX_CHARS - 1].rstrip() + "…"
            constraints_clause = f"Constraints: {joined_constraints}"
        for ng in getattr(objective, "non_goals", None) or ():
            _append_unique(
                non_goals,
                seen_non_goals,
                _clean_text(ng, max_chars=MAX_HANDOFF_NON_GOAL_CHARS),
                limit=MAX_HANDOFF_NON_GOALS,
            )
    elif not objective_refused:
        for fb_pkt, fb_clauses in ((parent_handoff_packet, parent_clauses), (prior_handoff_packet, prior_clauses)):
            if fb_pkt is None:
                continue
            pkt_obj_id = str(fb_pkt.objective_id or "").strip() or None
            if requested_obj_id and pkt_obj_id != requested_obj_id:
                continue
            if objective_clause is None and fb_clauses.get("objective"):
                objective_clause = f"Objective: {_clean_clause_value(fb_clauses['objective'], max_chars=_CONTRACT_OBJECTIVE_MAX_CHARS)}"
            if constraints_clause is None and fb_clauses.get("constraints"):
                constraints_clause = f"Constraints: {_clean_clause_value(fb_clauses['constraints'], max_chars=_CONTRACT_CONSTRAINTS_MAX_CHARS)}"

    plan_clause: Optional[str] = None
    if plan is not None:
        plan_goal = _clean_clause_value(getattr(plan, "goal_summary", None), max_chars=_CONTRACT_PLAN_MAX_CHARS)
        if plan_goal and plan_goal not in f"{intent_clause or ''} {objective_clause or ''}":
            plan_clause = f"Plan: {plan_goal}"
        _collect_plan_or_digest_items(
            plan,
            clarifications=clarifications,
            seen_clarifications=seen_clarifications,
            rejected=rejected,
            seen_rejected=seen_rejected,
        )
    elif not objective_refused:
        for fb_pkt, fb_clauses in ((parent_handoff_packet, parent_clauses), (prior_handoff_packet, prior_clauses)):
            if fb_pkt is None or not fb_clauses.get("plan"):
                continue
            pkt_obj_id = str(fb_pkt.objective_id or "").strip() or None
            if requested_obj_id and pkt_obj_id and pkt_obj_id != requested_obj_id:
                continue
            fb_plan = _clean_clause_value(fb_clauses["plan"], max_chars=_CONTRACT_PLAN_MAX_CHARS)
            if fb_plan and fb_plan not in f"{intent_clause or ''} {objective_clause or ''}":
                plan_clause = f"Plan: {fb_plan}"
                break

    if parent_task is not None and getattr(parent_task, "execution_digest", None) is not None:
        _collect_plan_or_digest_items(
            parent_task.execution_digest,
            clarifications=clarifications,
            seen_clarifications=seen_clarifications,
            rejected=rejected,
            seen_rejected=seen_rejected,
        )

    # Backfill remaining capacity from parent_handoff_packet / prior_handoff_packet AFTER newer local store entries.
    # Never resurrect removed non-goals when ObjectiveRecord loaded, when objective was refused, or across different objectives.
    for fb_pkt in fallback_packets:
        pkt_obj_id = str(fb_pkt.objective_id or "").strip() or None
        can_backfill_non_goals = (
            objective is None
            and not objective_refused
            and (not requested_obj_id or pkt_obj_id == requested_obj_id)
        )
        if can_backfill_non_goals:
            for item in fb_pkt.non_goals:
                _append_unique(
                    non_goals,
                    seen_non_goals,
                    _clean_text(item, max_chars=MAX_HANDOFF_NON_GOAL_CHARS),
                    limit=MAX_HANDOFF_NON_GOALS,
                )
        for item in fb_pkt.resolved_clarifications:
            _append_unique(
                clarifications,
                seen_clarifications,
                _clean_text(item, max_chars=MAX_HANDOFF_CLARIFICATION_CHARS),
                limit=MAX_HANDOFF_CLARIFICATIONS,
            )
        for item in fb_pkt.rejected_approaches:
            _append_unique(
                rejected,
                seen_rejected,
                _clean_text(item, max_chars=MAX_HANDOFF_REJECTED_CHARS),
                limit=MAX_HANDOFF_REJECTED_APPROACHES,
            )

    clean_instructions = _clean_clause_value(instructions, max_chars=_CONTRACT_ASSIGNMENT_MAX_CHARS)
    assignment_clause = f"Assignment: {clean_instructions}" if clean_instructions else None

    contract_summary = _compose_contract_summary(
        intent_clause=intent_clause,
        objective_clause=objective_clause,
        constraints_clause=constraints_clause,
        plan_clause=plan_clause,
        assignment_clause=assignment_clause,
    )

    artifact_handles = _collect_artifact_handles(
        artifact_repository=artifact_repository,
        team_id=team_id,
        verified_person=verified_person,
        task_ids=lookup_task_ids,
        subtask_attachments=subtask_attachments,
        ledger_artifacts=ledger_artifacts,
        parent_handoff_packet=parent_handoff_packet,
        prior_handoff_packet=prior_handoff_packet,
        scope=workspace_scope,
        logger=log,
    )

    anchor_hints: list[str] = []
    for fb_pkt in fallback_packets:
        if fb_pkt.workspace_anchor is not None and fb_pkt.workspace_anchor.repo_rel_path:
            anchor_hints.append(fb_pkt.workspace_anchor.repo_rel_path)
    for handle in artifact_handles:
        if handle.storage_path:
            anchor_hints.append(handle.storage_path)
    if parent_task is not None:
        for entry in getattr(parent_task, "execution_history", None) or ():
            details = getattr(entry, "details", None)
            if not isinstance(details, Mapping):
                continue
            for call in details.get("tool_calls") or ():
                if not isinstance(call, Mapping):
                    continue
                for wd in call.get("work_dirs") or ():
                    if isinstance(wd, str) and wd.strip():
                        anchor_hints.append(wd.strip())
                for p in call.get("paths") or ():
                    if isinstance(p, str) and p.strip():
                        anchor_hints.append(p.strip())

    workspace_anchor = _build_workspace_anchor(
        workspace_scope,
        candidate_hints=anchor_hints,
        logger=log,
    )
    if workspace_anchor is None:
        for fb_pkt in fallback_packets:
            if fb_pkt.workspace_anchor is not None:
                workspace_anchor = fb_pkt.workspace_anchor
                break

    inherited_taint = _collect_inherited_taint(
        conversation_store=conversation_store,
        task_ids=lookup_task_ids,
        parent_handoff_packet=parent_handoff_packet,
        prior_handoff_packet=prior_handoff_packet,
        prior_inherited_taint=prior_inherited_taint,
        logger=log,
    )

    return WorkerHandoffPacketV1(
        root_task_id=clean_root,
        parent_task_id=clean_parent,
        objective_id=authorized_obj_id,
        domain_profile=effective_domain,
        intent_version=intent_version,
        contract_summary=contract_summary,
        non_goals=tuple(non_goals[:MAX_HANDOFF_NON_GOALS]),
        resolved_clarifications=tuple(clarifications[:MAX_HANDOFF_CLARIFICATIONS]),
        rejected_approaches=tuple(rejected[:MAX_HANDOFF_REJECTED_APPROACHES]),
        artifact_handles=artifact_handles,
        workspace_anchor=workspace_anchor,
        inherited_taint=inherited_taint,
    )


def _format_handoff_body(
    packet: WorkerHandoffPacketV1,
    *,
    contract_chars: int,
    max_non_goals: int,
    max_clarifications: int,
    max_rejected: int,
    max_artifacts: int,
    compact_artifacts: bool,
) -> str:
    header_fields = [
        f"root_task_id={_clean_text(packet.root_task_id, max_chars=128)}",
        f"parent_task_id={_clean_text(packet.parent_task_id, max_chars=128)}",
        f"domain_profile={packet.domain_profile}",
        f"intent_version={packet.intent_version}",
    ]
    if packet.objective_id:
        header_fields.append(f"objective_id={_clean_text(packet.objective_id, max_chars=128)}")
    lines = ["Worker Handoff Packet (v1): " + ", ".join(header_fields)]
    lines.append(f"Contract: {_clean_text(packet.contract_summary, max_chars=contract_chars)}")

    if packet.workspace_anchor is not None:
        anchor_bits = []
        if packet.workspace_anchor.repo_rel_path:
            anchor_bits.append(f"repo={_clean_text(packet.workspace_anchor.repo_rel_path, max_chars=120)}")
        if packet.workspace_anchor.git_branch:
            anchor_bits.append(f"branch={_clean_text(packet.workspace_anchor.git_branch, max_chars=80)}")
        if packet.workspace_anchor.head_sha:
            anchor_bits.append(f"head={_clean_text(packet.workspace_anchor.head_sha, max_chars=16)}")
        if anchor_bits:
            lines.append("Workspace Anchor: " + ", ".join(anchor_bits))

    if packet.non_goals and max_non_goals > 0:
        lines.append("Non-goals:")
        for item in packet.non_goals[:max_non_goals]:
            lines.append(f"- {_clean_text(item, max_chars=MAX_HANDOFF_NON_GOAL_CHARS)}")

    if packet.resolved_clarifications and max_clarifications > 0:
        lines.append("Resolved clarifications:")
        for item in packet.resolved_clarifications[:max_clarifications]:
            lines.append(f"- {_clean_text(item, max_chars=MAX_HANDOFF_CLARIFICATION_CHARS)}")

    if packet.rejected_approaches and max_rejected > 0:
        lines.append("Rejected approaches:")
        for item in packet.rejected_approaches[:max_rejected]:
            lines.append(f"- {_clean_text(item, max_chars=MAX_HANDOFF_REJECTED_CHARS)}")

    if packet.artifact_handles and max_artifacts > 0:
        lines.append("Artifacts:")
        for handle in packet.artifact_handles[:max_artifacts]:
            parts = [f"id={_clean_text(handle.artifact_id, max_chars=80)}"]
            if handle.label:
                parts.append(f"label={_clean_text(handle.label, max_chars=40)}")
            if not compact_artifacts:
                if handle.storage_path:
                    parts.append(f"path={_clean_text(handle.storage_path, max_chars=120)}")
                if handle.summary:
                    parts.append(f"summary={_clean_text(handle.summary, max_chars=100)}")
            lines.append("- " + ", ".join(parts))

    if packet.inherited_taint.external_content_tainted:
        srcs = ", ".join(_clean_text(s, max_chars=60) for s in packet.inherited_taint.taint_sources[:6]) or "external"
        lines.append(f"Inherited taint: external_content_tainted=true (sources: {srcs})")
    else:
        lines.append("Inherited taint: external_content_tainted=false")

    body = neutralize_fence_tags("\n".join(lines))
    return f'<{WORKER_HANDOFF_FENCE_TAG} schema_version="1" read_only="true">\n{body}\n</{WORKER_HANDOFF_FENCE_TAG}>'


def render_worker_handoff_packet(
    packet: Optional[WorkerHandoffPacketV1],
    *,
    max_tokens: int = WORKER_HANDOFF_PACKET_MAX_TOKENS,
    estimate_tokens_fn: Callable[[str], int] = estimate_tokens,
) -> str:
    """Render ``packet`` into a bounded, redacted, structurally fenced block within ``max_tokens``."""

    if packet is None:
        return ""
    budget = max(120, int(max_tokens or WORKER_HANDOFF_PACKET_MAX_TOKENS))
    stages = (
        (MAX_HANDOFF_CONTRACT_CHARS, MAX_HANDOFF_NON_GOALS, MAX_HANDOFF_CLARIFICATIONS, MAX_HANDOFF_REJECTED_APPROACHES, MAX_HANDOFF_ARTIFACTS, False),
        (900, MAX_HANDOFF_NON_GOALS, MAX_HANDOFF_CLARIFICATIONS, MAX_HANDOFF_REJECTED_APPROACHES, MAX_HANDOFF_ARTIFACTS, True),
        (700, 6, 4, 4, 6, True),
        (500, 4, 2, 2, 3, True),
        (320, 2, 1, 1, 2, True),
        (180, 0, 0, 0, 0, True),
    )
    rendered = ""
    for stage in stages:
        rendered = _format_handoff_body(
            packet,
            contract_chars=stage[0],
            max_non_goals=stage[1],
            max_clarifications=stage[2],
            max_rejected=stage[3],
            max_artifacts=stage[4],
            compact_artifacts=stage[5],
        )
        if estimate_tokens_fn(rendered) <= budget:
            return rendered
    return rendered


def propagate_handoff_packet_taint(
    agent: Any,
    *,
    packet: Optional[WorkerHandoffPacketV1],
    task_id: Optional[str] = None,
) -> bool:
    """Monotonically record inherited external-content taint from ``packet`` into durable TurnProvenance."""

    if packet is None or not packet.inherited_taint.external_content_tainted:
        return False
    sources = tuple(packet.inherited_taint.taint_sources) or ("inherited_handoff_taint",)
    record_durable_task_taint(
        agent,
        tainted=True,
        taint_sources=sources,
        task_id=task_id,
    )
    return True


__all__ = [
    "WorkerHandoffAssemblyError",
    "assemble_worker_handoff_packet",
    "propagate_handoff_packet_taint",
    "render_worker_handoff_packet",
    "resolve_delegation_lineage",
]
