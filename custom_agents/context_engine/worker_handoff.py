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
)
from storage.artifact_repository import STATE_ACTIVE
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
_REJECTED_STATES: frozenset[str] = frozenset({"failed", "cancelled", "abandoned", "dropped", "blocked"})
_ANSWERED_QUESTION_STATES: frozenset[str] = frozenset({"answered", "resolved", "closed"})


def _clean_text(value: Any, *, max_chars: int = 240) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    redacted = redact_coding_text(redact_text(raw))
    neutralized = neutralize_fence_tags(redacted)
    return sanitize_single_line_metadata(neutralized, fallback="", max_chars=max_chars)


def _safe_relative_path(raw_path: Optional[str], *, scope: Optional[WorkspaceScope]) -> Optional[str]:
    cleaned = str(raw_path or "").strip()
    if not cleaned or "\x00" in cleaned or "\\" in cleaned:
        return None
    p = Path(cleaned)
    if p.is_absolute():
        if scope is None or not is_within_roots(p, scope.roots):
            return None
        try:
            return str(p.resolve().relative_to(scope.home.resolve()))
        except ValueError:
            return p.name
    if ".." in p.parts:
        return None
    return cleaned[:240]


def _is_permit_binding(value: str) -> bool:
    return any(value.startswith(prefix) for prefix in _PERMIT_BINDING_PREFIXES)


def resolve_delegation_lineage(
    *,
    parent_task_info: Any,
    task_manager: Any = None,
) -> tuple[str, str]:
    """Resolve ``(root_task_id, parent_task_id)`` using the exact same priority as wire dispatch.

    Order:
    1. Signed authority token ``bound_to.id`` (when ``bound_to.type == 'root_task'`` and not a standing permit).
    2. ``parent_task_info.protocol1_root_task_id``.
    3. ``parent_task_info.task.worker_handoff_packet.root_task_id`` (nested worker delegation).
    4. ``task_manager.runtime_operations_coordinator.resolve_root_task_id(parent_task_id)``.
    5. ``parent_task_id`` itself.
    """

    parent_task = getattr(parent_task_info, "task", None)
    parent_task_id = str(getattr(parent_task, "task_id", "") or "").strip()
    if not parent_task_id:
        raise ValueError("resolve_delegation_lineage requires parent_task_info with a non-empty task_id.")

    meta = getattr(parent_task_info, "meta", None)
    gw = getattr(meta, "gateway_context", None) if meta is not None else None
    token = getattr(gw, "task_context", None) if gw is not None else None
    bound = getattr(token, "bound_to", None) if token is not None else None
    bound_type = str(getattr(bound, "type", "") or "").strip()
    bound_id = str(getattr(bound, "id", "") or "").strip()
    if bound_type == "root_task" and bound_id and not _is_permit_binding(bound_id):
        return bound_id, parent_task_id

    p1_root = str(getattr(parent_task_info, "protocol1_root_task_id", "") or "").strip()
    if p1_root:
        return p1_root, parent_task_id

    parent_packet = getattr(parent_task, "worker_handoff_packet", None)
    packet_root = str(getattr(parent_packet, "root_task_id", "") or "").strip() if parent_packet is not None else ""
    if packet_root:
        return packet_root, parent_task_id

    if task_manager is not None:
        ops = getattr(task_manager, "runtime_operations_coordinator", None)
        resolve_fn = getattr(ops, "resolve_root_task_id", None) if ops is not None else None
        if callable(resolve_fn):
            try:
                resolved = str(resolve_fn(parent_task_id) or "").strip()
                if resolved:
                    return resolved, parent_task_id
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug(
                    "Falling back to parent_task_id after resolve_root_task_id error for %s: %s",
                    parent_task_id,
                    exc,
                )

    return parent_task_id, parent_task_id


def _append_unique(target: list[str], seen: set[str], text: str, *, limit: int) -> None:
    if not text or text in seen or len(target) >= limit:
        return
    seen.add(text)
    target.append(text)


def _collect_ledger_fields(
    work_ledger: Any,
    *,
    task_ids: Sequence[str],
    clarifications: list[str],
    seen_clarifications: set[str],
    rejected: list[str],
    seen_rejected: set[str],
    artifacts_by_id: dict[str, HandoffArtifactHandleV1],
    scope: Optional[WorkspaceScope],
    logger: logging.Logger,
) -> tuple[int, Optional[str]]:
    if work_ledger is None:
        return 0, None
    max_intent_version = 0
    best_intent_text: Optional[str] = None
    get_task_fn = getattr(work_ledger, "get_task", None)
    list_labels_fn = getattr(work_ledger, "list_labels", None)

    for tid in task_ids:
        if callable(get_task_fn):
            try:
                row = get_task_fn(tid)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring WorkLedger get_task error for %s: %s", tid, exc)
                row = None
            if row is not None:
                ver = max(0, int(getattr(row, "intent_version", 0) or 0))
                text = _clean_text(getattr(row, "intent_text", None), max_chars=480)
                if ver > max_intent_version or (ver == max_intent_version and text and not best_intent_text):
                    max_intent_version = ver
                    if text:
                        best_intent_text = text

        if not callable(list_labels_fn):
            continue
        try:
            labels = list(list_labels_fn(task_id=tid, open_only=False) or ())
        except Exception as exc:  # noqa: BLE001
            logger.debug("Ignoring WorkLedger list_labels error for %s: %s", tid, exc)
            labels = []
        for label_row in labels:
            kind = str(getattr(label_row, "label_kind", "") or "").strip()
            state = str(getattr(label_row, "state", "") or "").strip().lower()
            meta = getattr(label_row, "metadata", None)
            meta_map = meta if isinstance(meta, Mapping) else {}
            short_label = str(getattr(label_row, "label", "") or "").strip()

            if kind == LABEL_KIND_QUESTION and state in _ANSWERED_QUESTION_STATES:
                q_text = _clean_text(meta_map.get("question_text") or getattr(label_row, "summary", ""), max_chars=90)
                a_text = _clean_text(meta_map.get("answer_text") or meta_map.get("resolution"), max_chars=130)
                entry = f"{q_text} -> {a_text}" if (q_text and a_text) else (a_text or q_text)
                _append_unique(clarifications, seen_clarifications, entry[:MAX_HANDOFF_CLARIFICATION_CHARS], limit=MAX_HANDOFF_CLARIFICATIONS)
            elif kind == LABEL_KIND_SUBTASK and state in _REJECTED_STATES:
                summary = _clean_text(
                    meta_map.get("failure_summary") or meta_map.get("reason") or getattr(label_row, "summary", ""),
                    max_chars=MAX_HANDOFF_REJECTED_CHARS,
                )
                if summary:
                    prefix = f"{short_label} ({state}): " if short_label else f"({state}): "
                    _append_unique(rejected, seen_rejected, (prefix + summary)[:MAX_HANDOFF_REJECTED_CHARS], limit=MAX_HANDOFF_REJECTED_APPROACHES)
            elif kind == LABEL_KIND_ATTACHMENT and len(artifacts_by_id) < MAX_HANDOFF_ARTIFACTS:
                rec_id = str(getattr(label_row, "record_id", "") or "").strip()[:128]
                if rec_id and rec_id not in artifacts_by_id:
                    artifacts_by_id[rec_id] = HandoffArtifactHandleV1(
                        artifact_id=rec_id,
                        label=short_label[:64] or None,
                        storage_path=_safe_relative_path(meta_map.get("storage_path") or meta_map.get("path"), scope=scope),
                        media_type=_clean_text(meta_map.get("media_type"), max_chars=100) or None,
                        sha256=_clean_text(meta_map.get("sha256"), max_chars=128) or None,
                        summary=_clean_text(getattr(label_row, "summary", "") or meta_map.get("filename"), max_chars=160) or None,
                    )
    return max_intent_version, best_intent_text


def _load_authorized_objective(
    objective_repository: Any,
    *,
    objective_id: Optional[str],
    team_id: Optional[str],
    owner_agent_id: Optional[str],
    verified_person: Optional[str],
    logger: logging.Logger,
) -> tuple[Optional[Any], Optional[str], bool]:
    """Load an ObjectiveRecord with fail-closed owner and team verification.

    Returns ``(objective_record, authorized_objective_id, ownership_refused)``.
    """

    clean_obj_id = str(objective_id or "").strip()
    if objective_repository is None or not clean_obj_id:
        return None, (clean_obj_id or None), False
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
                            "event=worker_handoff_objective_ownership_refused objective_id=%s person_id=%s",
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
                        "event=worker_handoff_objective_ownership_refused objective_id=%s",
                        clean_obj_id,
                    )
                    return None, None, True
                obj = candidate
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to load ObjectiveRecord for worker handoff packet; omitting objective fields. "
            "event=worker_handoff_objective_load_failed objective_id=%s error=%s",
            clean_obj_id,
            exc,
        )
        return None, None, False

    if obj is None:
        return None, clean_obj_id, False

    obj_team = str(getattr(obj, "team_id", None) or "").strip() or None
    if clean_team and obj_team and obj_team != clean_team:
        logger.warning(
            "Refused ObjectiveRecord for worker handoff packet due to team mismatch. "
            "event=worker_handoff_objective_ownership_refused objective_id=%s expected_team=%s actual_team=%s",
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
        logger.debug("Ignoring PlanRecord lookup error for worker handoff packet: %s", exc)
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
    prior_inherited_taint: Optional[HandoffInheritedTaintV1],
    logger: logging.Logger,
) -> HandoffInheritedTaintV1:
    tainted = False
    sources: set[str] = set()

    for prior in (
        getattr(parent_handoff_packet, "inherited_taint", None),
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
                "event=worker_handoff_taint_read_failed task_ids=%s error=%s",
                ",".join(task_ids),
                exc,
            )

    if tainted and not sources:
        sources.add("inherited_parent_taint")
    return HandoffInheritedTaintV1(
        external_content_tainted=tainted,
        taint_sources=tuple(sorted(sources)[:MAX_HANDOFF_TAINT_SOURCES]) if tainted else (),
    )


def _collect_artifact_handles(
    *,
    artifact_repository: Any,
    team_id: Optional[str],
    verified_person: Optional[str],
    task_ids: Sequence[str],
    subtask_attachments: Sequence[Any],
    parent_handoff_packet: Optional[WorkerHandoffPacketV1],
    artifacts_by_id: dict[str, HandoffArtifactHandleV1],
    scope: Optional[WorkspaceScope],
    logger: logging.Logger,
) -> tuple[HandoffArtifactHandleV1, ...]:
    clean_team = str(team_id or "").strip()
    clean_person = str(verified_person or "").strip() or None

    if artifact_repository is not None and clean_team:
        list_fn = getattr(artifact_repository, "list_artifacts", None)
        if callable(list_fn):
            for tid in task_ids:
                if len(artifacts_by_id) >= MAX_HANDOFF_ARTIFACTS:
                    break
                try:
                    rows = list_fn(
                        team_id=clean_team,
                        verified_person_id=clean_person,
                        include_team_shared=True,
                        states=(STATE_ACTIVE,),
                        source_task_id=tid,
                        limit=MAX_HANDOFF_ARTIFACTS,
                        system_override=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Ignoring ArtifactRepository list_artifacts error for %s: %s", tid, exc)
                    rows = []
                for row in rows or ():
                    aid = str(getattr(row, "artifact_id", "") or "").strip()[:128]
                    if not aid or aid in artifacts_by_id:
                        continue
                    row_owner = str(getattr(row, "owner_canonical_user_id", "") or "").strip() or None
                    if row_owner is not None and row_owner != clean_person:
                        continue
                    meta = getattr(row, "metadata", None)
                    meta_map = meta if isinstance(meta, Mapping) else {}
                    artifacts_by_id[aid] = HandoffArtifactHandleV1(
                        artifact_id=aid,
                        label=_clean_text(getattr(row, "artifact_kind", None), max_chars=64) or None,
                        storage_path=_safe_relative_path(getattr(row, "storage_path", None), scope=scope),
                        media_type=_clean_text(getattr(row, "media_type", None), max_chars=100) or None,
                        sha256=_clean_text(getattr(row, "sha256", None), max_chars=128) or None,
                        summary=_clean_text(meta_map.get("summary") or meta_map.get("title"), max_chars=160) or None,
                    )
                    if len(artifacts_by_id) >= MAX_HANDOFF_ARTIFACTS:
                        break

    for att in subtask_attachments or ():
        if len(artifacts_by_id) >= MAX_HANDOFF_ARTIFACTS:
            break
        aid = str(getattr(att, "attachment_id", "") or "").strip()[:128]
        if not aid or aid in artifacts_by_id:
            continue
        artifacts_by_id[aid] = HandoffArtifactHandleV1(
            artifact_id=aid,
            label="attachment",
            storage_path=_safe_relative_path(getattr(att, "storage_path", None), scope=scope),
            media_type=_clean_text(getattr(att, "mime_type", None), max_chars=100) or None,
            sha256=_clean_text(getattr(att, "sha256", None), max_chars=128) or None,
            summary=_clean_text(getattr(att, "filename", None), max_chars=160) or None,
        )

    if parent_handoff_packet is not None:
        for handle in parent_handoff_packet.artifact_handles:
            if len(artifacts_by_id) >= MAX_HANDOFF_ARTIFACTS:
                break
            if handle.artifact_id not in artifacts_by_id:
                artifacts_by_id[handle.artifact_id] = handle

    ordered = sorted(artifacts_by_id.values(), key=lambda h: (h.label or "", h.artifact_id))
    return tuple(ordered[:MAX_HANDOFF_ARTIFACTS])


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
    prior_inherited_taint: Optional[HandoffInheritedTaintV1] = None,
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
    artifacts_by_id: dict[str, HandoffArtifactHandleV1] = {}

    intent_version, ledger_intent_text = _collect_ledger_fields(
        work_ledger,
        task_ids=lookup_task_ids,
        clarifications=clarifications,
        seen_clarifications=seen_clarifications,
        rejected=rejected,
        seen_rejected=seen_rejected,
        artifacts_by_id=artifacts_by_id,
        scope=workspace_scope,
        logger=log,
    )
    if parent_handoff_packet is not None:
        intent_version = max(intent_version, int(parent_handoff_packet.intent_version or 0))
        for item in parent_handoff_packet.non_goals:
            _append_unique(non_goals, seen_non_goals, _clean_text(item, max_chars=MAX_HANDOFF_NON_GOAL_CHARS), limit=MAX_HANDOFF_NON_GOALS)
        for item in parent_handoff_packet.resolved_clarifications:
            _append_unique(clarifications, seen_clarifications, _clean_text(item, max_chars=MAX_HANDOFF_CLARIFICATION_CHARS), limit=MAX_HANDOFF_CLARIFICATIONS)
        for item in parent_handoff_packet.rejected_approaches:
            _append_unique(rejected, seen_rejected, _clean_text(item, max_chars=MAX_HANDOFF_REJECTED_CHARS), limit=MAX_HANDOFF_REJECTED_APPROACHES)

    requested_obj_id = objective_id or (
        parent_handoff_packet.objective_id if parent_handoff_packet is not None else None
    )
    objective, authorized_obj_id, objective_refused = _load_authorized_objective(
        objective_repository,
        objective_id=requested_obj_id,
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        verified_person=verified_person,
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

    contract_parts: list[str] = []
    if ledger_intent_text:
        contract_parts.append(f"Intent: {ledger_intent_text}")
    if objective is not None:
        outcome = _clean_text(getattr(objective, "desired_outcome", None), max_chars=300)
        if outcome:
            contract_parts.append(f"Objective: {outcome}")
        constraints = [
            _clean_text(c, max_chars=160)
            for c in (getattr(objective, "constraints", None) or ())
            if _clean_text(c, max_chars=160)
        ]
        if constraints:
            contract_parts.append("Constraints: " + "; ".join(constraints[:4]))
        for ng in getattr(objective, "non_goals", None) or ():
            _append_unique(non_goals, seen_non_goals, _clean_text(ng, max_chars=MAX_HANDOFF_NON_GOAL_CHARS), limit=MAX_HANDOFF_NON_GOALS)

    if plan is not None:
        plan_goal = _clean_text(getattr(plan, "goal_summary", None), max_chars=240)
        if plan_goal and plan_goal not in " ".join(contract_parts):
            contract_parts.append(f"Plan: {plan_goal}")
        for item in getattr(plan, "plan_items", None) or ():
            status_val = str(getattr(getattr(item, "status", None), "value", getattr(item, "status", "")) or "").lower()
            if status_val in _REJECTED_STATES:
                title = _clean_text(getattr(item, "title", ""), max_chars=120)
                detail = _clean_text(getattr(item, "status_detail", None) or getattr(item, "resolution_summary", None), max_chars=100)
                entry = f"{title} ({status_val}: {detail})" if detail else f"{title} ({status_val})"
                _append_unique(rejected, seen_rejected, entry[:MAX_HANDOFF_REJECTED_CHARS], limit=MAX_HANDOFF_REJECTED_APPROACHES)
        for unk in getattr(plan, "unknowns", None) or ():
            status_val = str(getattr(getattr(unk, "status", None), "value", getattr(unk, "status", "")) or "").lower()
            if status_val == "resolved":
                summ = _clean_text(getattr(unk, "summary", ""), max_chars=100)
                res = _clean_text(getattr(unk, "resolution_summary", None), max_chars=120)
                entry = f"{summ} -> {res}" if (summ and res) else (res or summ)
                _append_unique(clarifications, seen_clarifications, entry[:MAX_HANDOFF_CLARIFICATION_CHARS], limit=MAX_HANDOFF_CLARIFICATIONS)

    if parent_task is not None and getattr(parent_task, "execution_digest", None) is not None:
        digest = parent_task.execution_digest
        for item in getattr(digest, "plan_items", None) or ():
            status_val = str(getattr(getattr(item, "status", None), "value", getattr(item, "status", "")) or "").lower()
            if status_val in _REJECTED_STATES:
                title = _clean_text(getattr(item, "title", ""), max_chars=120)
                detail = _clean_text(getattr(item, "status_detail", None) or getattr(item, "resolution_summary", None), max_chars=100)
                entry = f"{title} ({status_val}: {detail})" if detail else f"{title} ({status_val})"
                _append_unique(rejected, seen_rejected, entry[:MAX_HANDOFF_REJECTED_CHARS], limit=MAX_HANDOFF_REJECTED_APPROACHES)
        for unk in getattr(digest, "unknowns", None) or ():
            status_val = str(getattr(getattr(unk, "status", None), "value", getattr(unk, "status", "")) or "").lower()
            if status_val == "resolved":
                summ = _clean_text(getattr(unk, "summary", ""), max_chars=100)
                res = _clean_text(getattr(unk, "resolution_summary", None), max_chars=120)
                entry = f"{summ} -> {res}" if (summ and res) else (res or summ)
                _append_unique(clarifications, seen_clarifications, entry[:MAX_HANDOFF_CLARIFICATION_CHARS], limit=MAX_HANDOFF_CLARIFICATIONS)

    clean_instructions = _clean_text(instructions, max_chars=520)
    if clean_instructions and (not contract_parts or clean_instructions not in " ".join(contract_parts)):
        contract_parts.append(f"Assignment: {clean_instructions}")

    contract_summary = " | ".join(part for part in contract_parts if part)
    if not contract_summary:
        contract_summary = "Execute delegated task."
    if len(contract_summary) > MAX_HANDOFF_CONTRACT_CHARS:
        contract_summary = contract_summary[: MAX_HANDOFF_CONTRACT_CHARS - 1].rstrip() + "…"

    artifact_handles = _collect_artifact_handles(
        artifact_repository=artifact_repository,
        team_id=team_id,
        verified_person=verified_person,
        task_ids=lookup_task_ids,
        subtask_attachments=subtask_attachments,
        parent_handoff_packet=parent_handoff_packet,
        artifacts_by_id=artifacts_by_id,
        scope=workspace_scope,
        logger=log,
    )
    anchor_hints: list[str] = []
    if parent_handoff_packet is not None and parent_handoff_packet.workspace_anchor is not None:
        if parent_handoff_packet.workspace_anchor.repo_rel_path:
            anchor_hints.append(parent_handoff_packet.workspace_anchor.repo_rel_path)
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
    if workspace_anchor is None and parent_handoff_packet is not None:
        workspace_anchor = parent_handoff_packet.workspace_anchor

    inherited_taint = _collect_inherited_taint(
        conversation_store=conversation_store,
        task_ids=lookup_task_ids,
        parent_handoff_packet=parent_handoff_packet,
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
    "assemble_worker_handoff_packet",
    "propagate_handoff_packet_taint",
    "render_worker_handoff_packet",
    "resolve_delegation_lineage",
]
