"""TeamLead-only read-only Dream topic recall tool implementation and thread search enrichment.

Enforces fail-closed TeamLead + verified-person isolation, active standing checks,
redirect resolution on ``merged_into_topic_id``, monotonic external-content taint
propagation, and per-resource authorization on ``'Changed since <date>'`` deltas.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import logging
from typing import Any, Optional

from access_control.ownership import (
    PRIVATE_READ,
    RESOURCE_CONVERSATION,
    private_access,
)
from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
from custom_agents.context_engine.dream_context import topic_matches_query_distinctively
from custom_agents.context_engine.thread_references import (
    _is_person_standing_active,
    _resolve_people_store_for_agent,
)
from custom_agents.dream_cue_learning import redact_dream_text
from custom_agents.turn_provenance import neutralize_fence_tags
from custom_agents.verified_sender import sanitize_single_line_metadata
from ua_kernel.memory_sensitivity import shown_as_sensitive
from storage.dream_topic_repository import (
    DreamDecisionRecord,
    DreamEpisodeRecord,
    DreamTopicRecord,
    SCOPE_KIND_PERSONAL,
    tokenize_dream_text,
)

logger = logging.getLogger(__name__)


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    if len(text) == 10 and text[4:5] == "-" and text[7:8] == "-":
        text = f"{text}T00:00:00+00:00"
    elif text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _clean_text(value: Any, *, max_chars: int = 240) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    return sanitize_single_line_metadata(
        neutralize_fence_tags(redact_dream_text(raw)),
        fallback="",
        max_chars=max_chars,
    )


def _clean_multiline(value: Any, *, max_chars: int = 600) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    cleaned = neutralize_fence_tags(redact_dream_text(raw)).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max(1, max_chars - 1)].rstrip() + "…"
    return cleaned


def _collect_linked_record_ids(
    topic: DreamTopicRecord,
    episodes: Sequence[DreamEpisodeRecord],
) -> dict[str, list[str]]:
    buckets: dict[str, set[str]] = {
        "conversation_ids": set(),
        "objective_ids": set(),
        "kb_page_ids": set(),
        "schedule_ids": set(),
        "artifact_ids": set(),
    }
    for key in buckets:
        for raw_val in topic.linked_records.get(key) or ():
            clean = str(raw_val or "").strip()
            if clean:
                buckets[key].add(clean)
    for ep in episodes:
        if ep.conversation_id:
            buckets["conversation_ids"].add(str(ep.conversation_id).strip())
        cites = ep.citations if isinstance(ep.citations, Mapping) else {}
        for cite_key, bucket_key in (
            ("conversation_ids", "conversation_ids"),
            ("objective_ids", "objective_ids"),
            ("kb_page_refs", "kb_page_ids"),
            ("schedule_ids", "schedule_ids"),
            ("artifact_paths", "artifact_ids"),
        ):
            for raw_val in cites.get(cite_key) or ():
                clean = str(raw_val or "").strip()
                if clean:
                    buckets[bucket_key].add(clean)
    return {k: sorted(v) for k, v in buckets.items()}


def _check_changed_since_authorized(
    *,
    agent: Any,
    team_id: str,
    owner_id: str,
    linked_ids: Mapping[str, Sequence[str]],
    since_dt: Optional[datetime],
    max_ep_turn_by_conv: Mapping[str, int] = (),
    explicit_changed_since: bool = False,
) -> tuple[list[dict[str, str]], list[str]]:
    """Verify every linked record against its owning store for ``owner_id`` and return compact deltas.

    Missing, deleted, revoked, or foreign records are silently omitted without revealing which.
    Returns compact metadata ``(kind, record_id, updated_at_utc)`` only (no body text), so
    unrelated later turns in a conversation do not taint a clean topic.
    """

    if since_dt is None:
        return [], []

    stores = getattr(agent, "stores", None)
    conv_store = getattr(stores, "conversation_store", None)
    kb_repo = getattr(stores, "knowledge_repository", None)
    sched_store = getattr(stores, "schedule_store", None)
    artifact_repo = getattr(stores, "artifact_repository", None)
    task_manager = getattr(agent, "task_manager", None)
    obj_repo = getattr(stores, "objective_repository", None) or getattr(
        task_manager, "objective_repository", None
    )

    deltas: list[dict[str, str]] = []
    taint_sources: set[str] = set()

    # 1. Conversations: report a conversation only when it has a turn strictly newer than
    #    the topic's latest consolidated turn in that conversation (checking the newest turn
    #    in SQL via get_recent_turns(..., limit=1, after_turn_index=...) so >20 newer turns
    #    are never missed and a turn finishing its answer never flags its own thread).
    if conv_store is not None and callable(getattr(conv_store, "get_thread_reference_snapshot", None)):
        get_recent_fn = getattr(conv_store, "get_recent_turns", None)
        get_turns_fn = getattr(conv_store, "get_conversation_turns", None)
        for cid in linked_ids.get("conversation_ids") or ():
            try:
                snap = conv_store.get_thread_reference_snapshot(cid)
            except Exception as exc:
                logger.debug("Ignoring linked conversation lookup failure in changed_since: %s", exc)
                continue
            if not isinstance(snap, Mapping):
                continue
            snap_owner = str(snap.get("owner_canonical_user_id") or "").strip() or None
            decision = private_access(
                person_id=owner_id,
                owner_id=snap_owner,
                resource_type=RESOURCE_CONVERSATION,
                resource_id=cid,
                action=PRIVATE_READ,
            )
            snap_team = str(snap.get("team_id") or "").strip()
            if not decision.allowed or (team_id and snap_team and snap_team != team_id):
                continue
            updated_raw = str(snap.get("updated_at") or "").strip()
            updated_dt = _parse_iso_utc(updated_raw)
            if updated_dt is None or updated_dt <= since_dt:
                continue
            max_consolidated_turn = int(max_ep_turn_by_conv.get(cid, 0) or 0) if isinstance(max_ep_turn_by_conv, Mapping) else 0
            if max_consolidated_turn > 0:
                latest_newer: Optional[Mapping[str, Any]] = None
                try:
                    if callable(get_recent_fn):
                        recent_rows = list(
                            get_recent_fn(
                                cid,
                                limit=1,
                                include_pending_delivery=False,
                                include_memory_review_turns=False,
                                after_turn_index=max_consolidated_turn,
                            )
                            or ()
                        )
                        if recent_rows and isinstance(recent_rows[-1], Mapping):
                            latest_newer = recent_rows[-1]
                    elif callable(get_turns_fn):
                        rows = list(
                            get_turns_fn(
                                conversation_id=cid,
                                start_turn=max_consolidated_turn + 1,
                                limit=200,
                                include_memory_review_turns=False,
                            )
                            or ()
                        )
                        if rows and isinstance(rows[-1], Mapping):
                            latest_newer = rows[-1]
                except Exception as exc:
                    logger.debug("Ignoring linked conversation turn lookup failure in changed_since: %s", exc)
                    continue
                if latest_newer is None:
                    continue
                if explicit_changed_since:
                    t_dt = _parse_iso_utc(latest_newer.get("updated_at") or latest_newer.get("created_at"))
                    if t_dt is None or t_dt <= since_dt:
                        continue
            deltas.append({"kind": "conversation", "record_id": cid, "updated_at_utc": updated_raw})

    # 2. Objectives
    if obj_repo is not None:
        get_obj_for_user = getattr(obj_repo, "get_objective_for_user", None)
        get_obj = getattr(obj_repo, "get_objective", None)
        agent_id = str(getattr(agent, "id", "") or "").strip()
        for oid in linked_ids.get("objective_ids") or ():
            obj = None
            try:
                if callable(get_obj_for_user):
                    obj = get_obj_for_user(oid, owner_canonical_user_id=owner_id, team_id=team_id)
                if obj is None and callable(get_obj) and agent_id:
                    cand = get_obj(oid, owner_agent_id=agent_id)
                    if cand is not None and not str(getattr(cand, "owner_canonical_user_id", "") or "").strip():
                        obj = cand
            except Exception as exc:
                logger.debug("Ignoring linked objective lookup failure in changed_since: %s", exc)
                continue
            if obj is None:
                continue
            obj_team = str(getattr(obj, "team_id", "") or "").strip()
            if team_id and obj_team and obj_team != team_id:
                continue
            obj_owner = str(getattr(obj, "owner_canonical_user_id", "") or "").strip() or None
            if obj_owner is not None and obj_owner != owner_id:
                continue
            updated_raw = str(getattr(obj, "updated_at", "") or "").strip()
            updated_dt = _parse_iso_utc(updated_raw)
            if updated_dt is None or updated_dt <= since_dt:
                continue
            deltas.append({"kind": "objective", "record_id": oid, "updated_at_utc": updated_raw})

    # 3. Knowledge base pages
    if kb_repo is not None:
        from custom_messages.records.knowledge import PageKey
        from ua_kernel.knowledge.vocabulary import KnowledgeSpace

        get_by_id = getattr(kb_repo, "get_page_by_id", None)
        get_page = getattr(kb_repo, "get_page", None)
        for kb_ref in linked_ids.get("kb_page_ids") or ():
            page = None
            try:
                if callable(get_by_id):
                    page = get_by_id(kb_ref)
                if page is None and callable(get_page):
                    slug_part = kb_ref.split("/", 1)[1] if "/" in kb_ref else kb_ref
                    for space_enum, space_owner in (
                        (KnowledgeSpace.PERSONAL, owner_id),
                        (KnowledgeSpace.TEAM, ""),
                    ):
                        cand = get_page(
                            PageKey(
                                team_id=team_id,
                                space=space_enum,
                                owner_person_id=space_owner,
                                slug=slug_part,
                            )
                        )
                        if cand is not None:
                            page = cand
                            break
            except Exception as exc:
                logger.debug("Ignoring linked KB page lookup failure in changed_since: %s", exc)
                continue
            if page is None:
                continue
            p_status = getattr(page, "status", "")
            p_status_val = str(getattr(p_status, "value", p_status) or "").strip().lower()
            if p_status_val != "active":
                continue
            p_team = str(getattr(page, "team_id", "") or "").strip()
            if team_id and p_team and p_team != team_id:
                continue
            p_space = getattr(page, "space", "")
            p_space_val = str(getattr(p_space, "value", p_space) or "").strip().lower()
            p_owner = str(
                getattr(page, "owner_person_id", "")
                or getattr(page, "owner_canonical_user_id", "")
                or ""
            ).strip() or None
            if p_space_val == "personal" and p_owner != owner_id:
                continue
            updated_raw = str(getattr(page, "updated_at_utc", "") or getattr(page, "updated_at", "") or "").strip()
            updated_dt = _parse_iso_utc(updated_raw)
            if updated_dt is None or updated_dt <= since_dt:
                continue
            deltas.append(
                {
                    "kind": "kb_page",
                    "record_id": str(getattr(page, "page_id", "") or kb_ref),
                    "updated_at_utc": updated_raw,
                }
            )

    # 4. Schedules
    if sched_store is not None:
        get_sched = getattr(sched_store, "get_scheduled_message", None) or getattr(sched_store, "get", None)
        get_row = getattr(sched_store, "get_row", None)
        for sid in linked_ids.get("schedule_ids") or ():
            try:
                sched = get_sched(sid) if callable(get_sched) else None
                row = get_row(sid) if callable(get_row) else None
            except Exception as exc:
                logger.debug("Ignoring linked schedule lookup failure in changed_since: %s", exc)
                continue
            if sched is None:
                continue
            sched_team = str(
                (row.get("team_id") if isinstance(row, Mapping) else "")
                or getattr(sched, "team_id", "")
                or ""
            ).strip()
            if team_id and sched_team and sched_team != team_id:
                continue
            sched_owner = owner_canonical_user_id_for_schedule(sched)
            if not sched_owner and isinstance(row, Mapping):
                sched_owner = str(row.get("owner_canonical_user_id") or "").strip() or None
            if sched_owner != owner_id:
                continue
            updated_raw = str(
                (row.get("updated_at") if isinstance(row, Mapping) else "")
                or (row.get("last_run_at") if isinstance(row, Mapping) else "")
                or (row.get("created_at") if isinstance(row, Mapping) else "")
                or getattr(sched, "updated_at", "")
                or getattr(sched, "last_run_at", "")
                or getattr(sched, "created_at", "")
                or ""
            ).strip()
            updated_dt = _parse_iso_utc(updated_raw)
            if updated_dt is None or updated_dt <= since_dt:
                continue
            deltas.append({"kind": "schedule", "record_id": sid, "updated_at_utc": updated_raw})

    # 5. Artifacts
    if artifact_repo is not None:
        get_art = getattr(artifact_repo, "get_artifact", None)
        get_art_by_path = getattr(artifact_repo, "get_artifact_by_path", None)
        for art_ref in linked_ids.get("artifact_ids") or ():
            art = None
            try:
                if callable(get_art):
                    art = get_art(art_ref, team_id=team_id, verified_person_id=owner_id)
                if art is None and callable(get_art_by_path):
                    art = get_art_by_path(art_ref, team_id=team_id, verified_person_id=owner_id)
            except TypeError:
                try:
                    art = get_art(art_ref) if callable(get_art) else None
                except Exception as exc:
                    logger.debug("Ignoring fallback artifact lookup failure in changed_since: %s", exc)
                    continue
            except Exception as exc:
                logger.debug("Ignoring linked artifact lookup failure in changed_since: %s", exc)
                continue
            if art is None:
                continue
            art_team = str(
                getattr(art, "team_id", "")
                or (art.get("team_id") if isinstance(art, Mapping) else "")
                or ""
            ).strip()
            if team_id and art_team and art_team != team_id:
                continue
            art_owner = str(
                getattr(art, "owner_canonical_user_id", "")
                or (art.get("owner_canonical_user_id") if isinstance(art, Mapping) else "")
                or ""
            ).strip() or None
            if art_owner != owner_id:
                continue
            updated_raw = str(
                getattr(art, "updated_at", "")
                or getattr(art, "created_at", "")
                or (art.get("updated_at") if isinstance(art, Mapping) else "")
                or (art.get("created_at") if isinstance(art, Mapping) else "")
                or ""
            ).strip()
            updated_dt = _parse_iso_utc(updated_raw)
            if updated_dt is None or updated_dt <= since_dt:
                continue
            deltas.append({"kind": "artifact", "record_id": art_ref, "updated_at_utc": updated_raw})
            art_tainted = bool(
                getattr(art, "external_content_tainted", False)
                or (art.get("external_content_tainted") if isinstance(art, Mapping) else False)
            )
            if art_tainted:
                taint_sources.add(f"changed_artifact:{art_ref}")

    deltas.sort(key=lambda item: (item["updated_at_utc"], item["kind"], item["record_id"]), reverse=True)
    return deltas, sorted(taint_sources)


def _format_decision_item(dec: DreamDecisionRecord) -> dict[str, Any]:
    return {
        "decision_id": dec.decision_id,
        "decision_key": _clean_text(dec.decision_key, max_chars=80),
        "decision_text": _clean_text(dec.decision_text, max_chars=240),
        "statement_kind": dec.statement_kind,
        "status": dec.status,
        "valid_from_utc": dec.valid_from_utc,
        "valid_until_utc": dec.valid_until_utc,
        "superseded_by_decision_id": dec.superseded_by_decision_id,
        "retraction_reason": _clean_text(dec.retraction_reason, max_chars=160) if dec.retraction_reason else None,
        "external_content_tainted": bool(dec.external_content_tainted),
    }


def _format_episode_item(ep: DreamEpisodeRecord) -> dict[str, Any]:
    return {
        "episode_id": ep.episode_id,
        "conversation_id": ep.conversation_id,
        "turn_indices": list(ep.turn_indices),
        "episode_title": _clean_text(ep.episode_title, max_chars=120),
        "episode_summary": _clean_multiline(ep.episode_summary, max_chars=400),
        "started_at_utc": ep.started_at_utc,
        "ended_at_utc": ep.ended_at_utc,
        "external_content_tainted": bool(ep.external_content_tainted),
    }


def _render_topic_history_entry(
    *,
    agent: Any,
    dream_repo: Any,
    team_id: str,
    owner_id: str,
    topic: DreamTopicRecord,
    redirected_from_topic_id: Optional[str],
    include_superseded: bool,
    include_retracted: bool,
    changed_since: str,
) -> tuple[dict[str, Any], list[str]]:
    statuses_wanted = ["active"]
    if include_superseded:
        statuses_wanted.append("superseded")
    if include_retracted:
        statuses_wanted.append("retracted")
    decisions = dream_repo.list_decisions(
        team_id=team_id,
        owner_scope_key=owner_id,
        topic_id=topic.topic_id,
        statuses=tuple(statuses_wanted),
        scope_kind=SCOPE_KIND_PERSONAL,
    )
    raw_episodes = dream_repo.list_episodes(
        team_id=team_id,
        owner_scope_key=owner_id,
        topic_id=topic.topic_id,
        limit=51,
        order_by="newest",
        scope_kind=SCOPE_KIND_PERSONAL,
    )
    episodes_truncated = len(raw_episodes) > 50
    episodes = list(reversed(raw_episodes[:50]))
    since_raw = str(changed_since or "").strip() or str(topic.last_active_at_utc or "").strip()
    since_dt = _parse_iso_utc(since_raw)
    linked_ids = _collect_linked_record_ids(topic, episodes)
    max_ep_turn_by_conv: dict[str, int] = {}
    for ep in episodes:
        ep_cid = str(ep.conversation_id or "").strip()
        if ep_cid and ep.turn_indices:
            max_ep_turn_by_conv[ep_cid] = max(
                max_ep_turn_by_conv.get(ep_cid, 0),
                max(int(i) for i in ep.turn_indices),
            )
    changed_records, changed_taint_sources = _check_changed_since_authorized(
        agent=agent,
        team_id=team_id,
        owner_id=owner_id,
        linked_ids=linked_ids,
        since_dt=since_dt,
        max_ep_turn_by_conv=max_ep_turn_by_conv,
        explicit_changed_since=bool(str(changed_since or "").strip()),
    )

    taint_sources: set[str] = set(changed_taint_sources)
    is_tainted = bool(topic.external_content_tainted)
    if topic.external_content_tainted:
        taint_sources.add(f"dream_topic:{topic.topic_id}")
        taint_sources.update(str(s) for s in topic.taint_sources if str(s or "").strip())
    for ep in episodes:
        if ep.external_content_tainted:
            is_tainted = True
            taint_sources.add(f"dream_topic:{topic.topic_id}")
            taint_sources.update(str(s) for s in ep.taint_sources if str(s or "").strip())
    for dec in decisions:
        if dec.external_content_tainted:
            is_tainted = True
            taint_sources.add(f"dream_topic:{topic.topic_id}")
            taint_sources.update(str(s) for s in dec.taint_sources if str(s or "").strip())
    if changed_taint_sources:
        is_tainted = True

    entry: dict[str, Any] = {
        "topic_id": topic.topic_id,
        "slug": topic.slug,
        "title": _clean_text(topic.title, max_chars=120),
        "status": topic.status,
        "sensitive": shown_as_sensitive(topic.sensitivity),
        "summary_text": _clean_multiline(topic.summary_text, max_chars=800),
        "open_loops": [_clean_text(loop, max_chars=160) for loop in topic.open_loops[:10]],
        "tags": [_clean_text(tag, max_chars=48) for tag in topic.tags[:12]],
        "last_active_at_utc": topic.last_active_at_utc,
        "touch_count": int(topic.touch_count),
        "external_content_tainted": is_tainted,
        "taint_sources": sorted(taint_sources)[:32],
        "decisions": [_format_decision_item(d) for d in decisions],
        "episodes": [_format_episode_item(e) for e in episodes],
        "episodes_truncated": bool(episodes_truncated),
        "changed_since_utc": since_raw or None,
        "changed_since": changed_records,
    }
    if redirected_from_topic_id and redirected_from_topic_id != topic.topic_id:
        entry["redirected_from_topic_id"] = redirected_from_topic_id
    return entry, sorted(taint_sources)


def recall_topic_history_for_agent(
    agent: Any,
    *,
    owner_canonical_user_id: Optional[str],
    topic_id: str = "",
    query: str = "",
    include_superseded: bool = True,
    include_retracted: bool = True,
    include_dormant: bool = True,
    changed_since: str = "",
    limit: int = 5,
) -> dict[str, Any]:
    """Execute TeamLead-only, verified-person-scoped read-only ``recall_topic_history``."""

    if getattr(agent, "is_team_lead", False) is not True:
        return {
            "error": "recall_topic_history_team_lead_only",
            "message": "Personal topic history is available only to the Team Lead.",
        }

    clean_owner = str(owner_canonical_user_id or "").strip()
    if not clean_owner:
        return {
            "error": "conversation_history_requires_registered_user",
            "message": "Personal topic history is available only for registered users.",
        }

    team_id = str(getattr(agent, "team_id", "") or "").strip()
    stores = getattr(agent, "stores", None)
    dream_repo = getattr(stores, "dream_topic_repository", None)
    dream_ranker = getattr(stores, "dream_recall_ranker", None)
    if dream_repo is None or not team_id:
        return {"error": "DreamTopicRepository not initialized"}

    # Verify active person standing when people store is configured (fail-closed if departed/inactive).
    try:
        people_store = _resolve_people_store_for_agent(agent)
    except Exception as exc:
        logger.warning(
            "Failed to resolve people directory for recall_topic_history; failing closed. "
            "event=recall_topic_history_people_store_failed error=%s",
            exc,
        )
        return {
            "error": "topic_history_access_refused",
            "message": "Personal topic history could not be opened right now.",
        }
    if people_store is not None:
        standing_ok, _reason = _is_person_standing_active(
            people_store,
            team_id=team_id,
            person_id=clean_owner,
            logger=getattr(agent, "logger", logger),
        )
        if not standing_ok:
            return {
                "error": "topic_history_access_refused",
                "message": "Personal topic history could not be opened for this account.",
            }

    if changed_since and _parse_iso_utc(changed_since) is None:
        return {"error": "Invalid changed_since timestamp; expected ISO-8601 timestamp or YYYY-MM-DD date."}

    from runtime_settings.memory_config import dream_consolidation_enabled

    if not dream_consolidation_enabled(getattr(agent, "memory_config", None)):
        return {
            "error": "dream_topic_history_disabled",
            "message": "Personal topic history is disabled in configuration.",
        }

    safe_limit = max(1, min(int(limit or 5), 10))
    statuses: tuple[str, ...] = ("active", "dormant") if include_dormant else ("active",)
    clean_tid = str(topic_id or "").strip()
    clean_query = str(query or "").strip()

    matched_topics: list[tuple[DreamTopicRecord, Optional[str]]] = []
    try:
        if clean_tid:
            resolved = dream_repo.get_topic(
                team_id=team_id,
                owner_scope_key=clean_owner,
                topic_id=clean_tid,
                resolve_redirect=True,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            if resolved is None or resolved.status not in statuses:
                return {
                    "error": "topic_not_found",
                    "message": "No matching personal topic was found.",
                }
            matched_topics.append((resolved, clean_tid if resolved.topic_id != clean_tid else None))
        elif clean_query:
            if dream_ranker is not None:
                ranked = dream_ranker.rank(
                    team_id=team_id,
                    owner_scope_key=clean_owner,
                    query=clean_query,
                    limit=safe_limit,
                    include_tainted=True,
                    statuses=statuses,
                    scope_kind=SCOPE_KIND_PERSONAL,
                )
                for cand in ranked.candidates[:safe_limit]:
                    matched_topics.append((cand.topic, None))
            else:
                q_low = clean_query.casefold()
                listed = dream_repo.list_topics(
                    team_id=team_id,
                    owner_scope_key=clean_owner,
                    statuses=statuses,
                    include_tainted=True,
                    limit=200,
                    order_by="recent",
                    scope_kind=SCOPE_KIND_PERSONAL,
                )
                for topic in listed:
                    hay = f"{topic.title} {topic.slug} {topic.summary_text}".casefold()
                    if q_low in hay:
                        matched_topics.append((topic, None))
                        if len(matched_topics) >= safe_limit:
                            break
        else:
            listed = dream_repo.list_topics(
                team_id=team_id,
                owner_scope_key=clean_owner,
                statuses=statuses,
                include_tainted=True,
                limit=safe_limit,
                order_by="recent",
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            for topic in listed[:safe_limit]:
                matched_topics.append((topic, None))

        rendered_topics: list[dict[str, Any]] = []
        all_taint_sources: set[str] = set()
        any_tainted = False
        for topic, redirected_from in matched_topics:
            entry, sources = _render_topic_history_entry(
                agent=agent,
                dream_repo=dream_repo,
                team_id=team_id,
                owner_id=clean_owner,
                topic=topic,
                redirected_from_topic_id=redirected_from,
                include_superseded=include_superseded,
                include_retracted=include_retracted,
                changed_since=changed_since,
            )
            rendered_topics.append(entry)
            if entry["external_content_tainted"]:
                any_tainted = True
            all_taint_sources.update(sources)
    except Exception as exc:
        logger.warning(
            "Dream topic history read failed; returning structured unavailable error. "
            "event=recall_topic_history_unavailable team_id=%s error=%s",
            team_id,
            exc,
        )
        return {
            "error": "topic_history_unavailable",
            "message": "Personal topic history could not be opened right now.",
        }

    return {
        "returned": len(rendered_topics),
        "external_content_tainted": any_tainted,
        "taint_sources": sorted(all_taint_sources)[:32],
        "topics": rendered_topics,
    }


def enrich_search_past_threads_with_dream_topics(
    agent: Any,
    *,
    owner_canonical_user_id: str,
    query: str,
    tags: Optional[Sequence[str]],
    cards: Sequence[dict[str, Any]],
    limit: int = 5,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Attach ranked Dream topic matches to ``search_past_threads`` output cleanly.

    Returns ``(dream_topic_summaries, tainted_topic_ids)``. Annotates matching
    thread cards in-place with ``dream_topic_ids``.
    """

    if getattr(agent, "is_team_lead", False) is not True:
        return [], []
    stores = getattr(agent, "stores", None)
    dream_repo = getattr(stores, "dream_topic_repository", None)
    dream_ranker = getattr(stores, "dream_recall_ranker", None)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    clean_owner = str(owner_canonical_user_id or "").strip()
    if dream_repo is None or dream_ranker is None or not team_id or not clean_owner:
        return [], []

    search_terms = " ".join(
        part
        for part in [str(query or "").strip(), *(str(t or "").strip() for t in (tags or ()))]
        if part
    ).strip()
    if not search_terms:
        return [], []

    query_tokens = set(tokenize_dream_text(search_terms))
    if not query_tokens:
        return [], []

    from runtime_settings.memory_config import dream_consolidation_enabled

    if not dream_consolidation_enabled(getattr(agent, "memory_config", None)):
        return [], []

    try:
        ranked = dream_ranker.rank(
            team_id=team_id,
            owner_scope_key=clean_owner,
            query=search_terms,
            limit=max(1, min(int(limit or 5) * 2, 12)),
            include_tainted=True,
            statuses=("active", "dormant"),
            scope_kind=SCOPE_KIND_PERSONAL,
        )
        if not ranked.candidates:
            return [], []

        cand_ids = [c.topic.topic_id for c in ranked.candidates]
        batch_loader = getattr(dream_repo, "list_active_decisions_for_topics", None)
        active_decs_by_topic = (
            dict(
                batch_loader(
                    team_id=team_id,
                    owner_scope_key=clean_owner,
                    topic_ids=cand_ids,
                    scope_kind=SCOPE_KIND_PERSONAL,
                )
                or {}
            )
            if callable(batch_loader)
            else {}
        )

        conv_to_topics: dict[str, list[str]] = {}
        dream_summaries: list[dict[str, Any]] = []
        tainted_topic_ids: list[str] = []
        max_results = max(1, min(int(limit or 5), 8))

        for cand in ranked.candidates:
            if len(dream_summaries) >= max_results:
                break
            topic = cand.topic
            active_decs = active_decs_by_topic.get(topic.topic_id)
            if active_decs is None:
                active_decs = list(
                    dream_repo.list_decisions(
                        team_id=team_id,
                        owner_scope_key=clean_owner,
                        topic_id=topic.topic_id,
                        statuses=("active",),
                        statement_kinds=("assert",),
                        scope_kind=SCOPE_KIND_PERSONAL,
                    )
                    or ()
                )
            if not topic_matches_query_distinctively(
                topic,
                query_tokens=query_tokens,
                active_decisions=active_decs,
                matched_cues=getattr(cand, "matched_cues", ()),
                strict_tainted=False,
            ):
                continue
            linked_cids = sorted(
                {str(c).strip() for c in (topic.linked_records.get("conversation_ids") or ()) if str(c or "").strip()}
            )
            for cid in linked_cids:
                conv_to_topics.setdefault(cid, []).append(topic.topic_id)
            is_tainted = bool(topic.external_content_tainted) or any(
                bool(d.external_content_tainted) for d in active_decs
            )
            if is_tainted:
                tainted_topic_ids.append(topic.topic_id)
            dream_summaries.append(
                {
                    "topic_id": topic.topic_id,
                    "slug": topic.slug,
                    "title": _clean_text(topic.title, max_chars=120),
                    "status": topic.status,
                    "sensitive": shown_as_sensitive(topic.sensitivity),
                    "last_active_at_utc": topic.last_active_at_utc,
                    "active_decisions": (
                        []
                        if is_tainted
                        else [_clean_text(d.decision_text, max_chars=140) for d in active_decs[:3]]
                    ),
                    "conversation_ids": linked_cids[:10],
                    "external_content_tainted": is_tainted,
                }
            )
    except Exception as exc:
        logger.warning(
            "Dream topic enrichment failed during search_past_threads; returning thread results only. "
            "event=search_past_threads_dream_enrichment_failed error=%s",
            exc,
        )
        return [], []

    for card in cards:
        cid = str(card.get("conversation_id") or "").strip()
        if cid and cid in conv_to_topics:
            card["dream_topic_ids"] = conv_to_topics[cid][:5]

    return dream_summaries, tainted_topic_ids


__all__ = [
    "enrich_search_past_threads_with_dream_topics",
    "recall_topic_history_for_agent",
]
