"""Deterministic, pure-Python Layer-4 research sources and artifacts brief.

Builds a bounded snapshot of visited/queried sources, saved research artifacts,
key findings/open unknowns, pending clarifications, and runtime budget hints for
``domain_profile=research`` turns without spawning subprocesses or making network
or model calls:
- Visited/queried sources are extracted from ``task.execution_history``
  (``turn_work_before_wait`` tool calls and structured ``research_source``
  entries), sanitized via ``sanitize_research_url`` (http/https only, no control
  characters, userinfo stripped, secret query params redacted).
- Saved research artifacts are collected from ``task.worker_handoff_packet``
  handles, owner-scoped ``ArtifactRepository.list_artifacts`` (strictly scoped by
  ``(team_id, verified_person)``, active state only, never ``system_override``),
  and tool-call ``artifact_ids``.
- Findings and open unknowns are extracted from ``task.execution_digest``.
- Rendered output is redacted, structural-fence-neutralized, wrapped in
  ``<research_sources_brief read_only="true">...</research_sources_brief>``, and
  strictly bounded within ``max_tokens`` so Layer-4 attachment preserves
  byte-identical Layers 1-3 prompt caching.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any, Optional

from custom_agents.context_engine.layer2_snapshot import neutralize_context_delta_tags
from custom_agents.token_estimation import estimate_tokens
from custom_agents.turn_provenance import RESEARCH_SOURCES_BRIEF_TAG, neutralize_fence_tags
from custom_agents.turn_work_notes import (
    RESEARCH_TOOL_NAMES as _RESEARCH_TOOL_NAMES,
    TURN_WORK_EVENT,
    redact_coding_text,
    sanitize_research_url as _sanitize_research_url,
)
from custom_agents.verified_sender import sanitize_single_line_metadata
from custom_messages.enums import MessageMetaType
from ua_kernel.redaction import redact_text

_LOGGER = logging.getLogger(__name__)

DEFAULT_RESEARCH_BRIEF_MAX_TOKENS = 280
MIN_RESEARCH_BRIEF_HEADROOM_TOKENS = 60
MAX_RESEARCH_SOURCES = 8
MAX_RESEARCH_ARTIFACTS = 6
MAX_RESEARCH_FINDINGS = 4
MAX_RESEARCH_UNKNOWNS = 4
MAX_RESEARCH_CLARIFICATIONS = 3

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>)\]]{4,320}", re.IGNORECASE)
_QUERY_FIELD_RE = re.compile(
    r"""["'](?:query|q|search_query)["']\s*:\s*["']([^"'\n]{1,180})["']"""
)


def sanitize_research_url(raw_url: str, *, max_chars: int = 180) -> Optional[str]:
    """Validate and sanitize an http(s) research URL, stripping credentials and redacting secret query params."""
    return _sanitize_research_url(raw_url, max_chars=max_chars)


@dataclass(frozen=True)
class ResearchSourceEntry:
    """One visited URL or search query recorded during the task."""

    tool: str
    status: str
    url: Optional[str] = None
    query: Optional[str] = None
    note: str = ""


@dataclass(frozen=True)
class ResearchArtifactEntry:
    """One active, owner-scoped research artifact handle."""

    artifact_id: str
    label: str
    kind: str = ""
    path: str = ""


@dataclass(frozen=True)
class ResearchSourcesState:
    """Bounded deterministic snapshot of research sources, artifacts, and open questions."""

    sources: tuple[ResearchSourceEntry, ...] = ()
    sources_overflow: int = 0
    artifacts: tuple[ResearchArtifactEntry, ...] = ()
    artifacts_overflow: int = 0
    findings: tuple[str, ...] = ()
    open_unknowns: tuple[str, ...] = ()
    pending_clarifications: tuple[str, ...] = ()
    budget_note: Optional[str] = None

    @property
    def has_content(self) -> bool:
        return bool(
            self.sources
            or self.artifacts
            or self.findings
            or self.open_unknowns
            or self.pending_clarifications
            or self.budget_note
        )


def _clean_text(value: object, *, max_chars: int = 160) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    redacted = redact_coding_text(redact_text(raw))
    neutralized = neutralize_fence_tags(neutralize_context_delta_tags(redacted))
    return sanitize_single_line_metadata(neutralized, fallback="", max_chars=max_chars)


def _safe_artifact_rel_path(raw_path: object) -> str:
    cleaned = str(raw_path or "").strip()
    if not cleaned or "\x00" in cleaned:
        return ""
    p = Path(cleaned)
    if p.is_absolute() or ".." in p.parts:
        return sanitize_single_line_metadata(p.name, fallback="", max_chars=80)
    return sanitize_single_line_metadata(cleaned, fallback="", max_chars=96)


def _extract_urls_and_query_from_call(call: Mapping[str, Any]) -> tuple[list[str], Optional[str]]:
    urls: list[str] = []
    raw_urls = call.get("urls")
    if isinstance(raw_urls, list):
        for item in raw_urls:
            if isinstance(item, str):
                safe = sanitize_research_url(item)
                if safe and safe not in urls:
                    urls.append(safe)

    query: Optional[str] = None
    raw_query = call.get("query")
    if isinstance(raw_query, str) and raw_query.strip():
        query = _clean_text(raw_query, max_chars=120) or None

    input_preview = str(call.get("input") or "").strip()
    if input_preview:
        parsed: Optional[Mapping[str, Any]] = None
        if input_preview.startswith("{"):
            try:
                loaded = json.loads(input_preview)
            except (json.JSONDecodeError, ValueError):
                loaded = None
            if isinstance(loaded, Mapping):
                parsed = loaded
        if parsed is not None:
            for key in ("url", "target_url"):
                val = parsed.get(key)
                if isinstance(val, str):
                    safe = sanitize_research_url(val)
                    if safe and safe not in urls:
                        urls.append(safe)
            if isinstance(parsed.get("urls"), list):
                for item in parsed["urls"]:
                    if isinstance(item, str):
                        safe = sanitize_research_url(item)
                        if safe and safe not in urls:
                            urls.append(safe)
            if query is None:
                for key in ("query", "q", "search_query"):
                    val = parsed.get(key)
                    if isinstance(val, str) and val.strip():
                        query = _clean_text(val, max_chars=120) or None
                        break
        else:
            if not urls:
                for match in _URL_IN_TEXT_RE.finditer(input_preview):
                    safe = sanitize_research_url(match.group(0))
                    if safe and safe not in urls:
                        urls.append(safe)
            if query is None:
                q_match = _QUERY_FIELD_RE.search(input_preview)
                if q_match:
                    query = _clean_text(q_match.group(1), max_chars=120) or None

    return urls, query


def _collect_sources_and_call_artifacts(
    task: Any,
) -> tuple[list[ResearchSourceEntry], list[ResearchArtifactEntry]]:
    sources_by_key: dict[tuple[str, str], ResearchSourceEntry] = {}
    artifacts_by_id: dict[str, ResearchArtifactEntry] = {}

    history = getattr(task, "execution_history", None) or ()
    for entry in history:
        details = getattr(entry, "details", None)
        if not isinstance(details, Mapping):
            continue
        event = str(details.get("event") or "").strip()
        if event == TURN_WORK_EVENT:
            raw_calls = details.get("tool_calls")
            if not isinstance(raw_calls, list):
                continue
            for call in raw_calls:
                if not isinstance(call, Mapping):
                    continue
                tool_name = sanitize_single_line_metadata(str(call.get("tool") or "").strip(), max_chars=40)
                if not tool_name:
                    continue
                status = sanitize_single_line_metadata(str(call.get("status") or "unknown").strip(), max_chars=24)
                is_research_tool = tool_name in _RESEARCH_TOOL_NAMES or bool(call.get("urls"))
                if not is_research_tool:
                    continue
                urls, query = _extract_urls_and_query_from_call(call)
                for safe_url in urls:
                    key = ("url", safe_url)
                    sources_by_key[key] = ResearchSourceEntry(
                        tool=tool_name,
                        status=status,
                        url=safe_url,
                        query=query,
                    )
                if not urls and query:
                    key = ("query", f"{tool_name}:{query.lower()}")
                    sources_by_key[key] = ResearchSourceEntry(
                        tool=tool_name,
                        status=status,
                        query=query,
                    )
                for raw_aid in call.get("artifact_ids") or ():
                    if isinstance(raw_aid, str) and raw_aid.strip():
                        clean_aid = sanitize_single_line_metadata(raw_aid, fallback="", max_chars=80)
                        if clean_aid and clean_aid not in artifacts_by_id:
                            artifacts_by_id[clean_aid] = ResearchArtifactEntry(
                                artifact_id=clean_aid,
                                label=tool_name,
                                kind=tool_name,
                            )
        elif event == "research_source":
            raw_url = details.get("url")
            safe_url = sanitize_research_url(str(raw_url)) if isinstance(raw_url, str) else None
            query = _clean_text(details.get("query"), max_chars=120) or None
            tool_name = sanitize_single_line_metadata(
                str(details.get("tool") or "research").strip(), fallback="research", max_chars=40
            )
            status = sanitize_single_line_metadata(
                str(details.get("status") or "ok").strip(), fallback="ok", max_chars=24
            )
            note = _clean_text(details.get("note") or details.get("title"), max_chars=100)
            if safe_url:
                sources_by_key[("url", safe_url)] = ResearchSourceEntry(
                    tool=tool_name, status=status, url=safe_url, query=query, note=note
                )
            elif query:
                sources_by_key[("query", f"{tool_name}:{query.lower()}")] = ResearchSourceEntry(
                    tool=tool_name, status=status, query=query, note=note
                )

    return list(sources_by_key.values()), list(artifacts_by_id.values())


def _collect_handoff_and_repo_artifacts(
    *,
    task: Any,
    artifact_repository: Any,
    team_id: Optional[str],
    verified_person: Optional[str],
    existing_artifacts: Sequence[ResearchArtifactEntry],
    logger: logging.Logger,
) -> list[ResearchArtifactEntry]:
    by_id: dict[str, ResearchArtifactEntry] = {item.artifact_id: item for item in existing_artifacts}

    handoff = getattr(task, "worker_handoff_packet", None)
    for handle in getattr(handoff, "artifact_handles", None) or ():
        aid = sanitize_single_line_metadata(getattr(handle, "artifact_id", ""), fallback="", max_chars=80)
        if not aid or aid in by_id:
            continue
        label = _clean_text(
            getattr(handle, "summary", "") or getattr(handle, "label", "") or aid,
            max_chars=80,
        )
        kind = sanitize_single_line_metadata(
            getattr(handle, "media_type", "") or getattr(handle, "label", ""),
            fallback="",
            max_chars=40,
        )
        rel_path = _safe_artifact_rel_path(getattr(handle, "storage_path", ""))
        by_id[aid] = ResearchArtifactEntry(artifact_id=aid, label=label, kind=kind, path=rel_path)

    clean_team = str(team_id or "").strip()
    clean_task_id = str(getattr(task, "task_id", "") or "").strip()
    clean_person = str(verified_person or "").strip() or None
    if (
        artifact_repository is not None
        and clean_team
        and clean_task_id
        and callable(getattr(artifact_repository, "list_artifacts", None))
    ):
        try:
            rows = artifact_repository.list_artifacts(
                team_id=clean_team,
                verified_person_id=clean_person,
                include_team_shared=True,
                states=("active",),
                source_task_id=clean_task_id,
                limit=MAX_RESEARCH_ARTIFACTS * 2,
                system_override=False,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed on optional artifact lookup
            logger.warning(
                "Failed to list owner-scoped artifacts for research brief; skipping repository artifacts. "
                "event=research_brief_artifact_lookup_failed team_id=%s task_id=%s error=%s",
                clean_team,
                clean_task_id,
                exc,
            )
            rows = ()
        for row in rows or ():
            row_owner = str(getattr(row, "owner_canonical_user_id", "") or "").strip()
            # Never expose another person's private artifact when verified_person is absent or mismatched.
            if clean_person is None:
                if row_owner:
                    continue
            elif row_owner and row_owner != clean_person:
                continue
            aid = sanitize_single_line_metadata(getattr(row, "artifact_id", ""), fallback="", max_chars=80)
            if not aid:
                continue
            kind = sanitize_single_line_metadata(
                getattr(row, "artifact_kind", "") or getattr(row, "source_tool_name", ""),
                fallback="",
                max_chars=40,
            )
            rel_path = _safe_artifact_rel_path(getattr(row, "storage_path", ""))
            label = kind or rel_path or aid
            by_id[aid] = ResearchArtifactEntry(artifact_id=aid, label=label, kind=kind, path=rel_path)

    return list(by_id.values())


def _extract_digest_lists(task: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    digest = getattr(task, "execution_digest", None)
    if digest is None:
        return (), ()
    if isinstance(digest, Mapping):
        raw_findings = digest.get("key_findings") or digest.get("findings") or ()
        raw_unknowns = digest.get("unknowns") or digest.get("open_questions") or ()
        summary = digest.get("summary") or digest.get("current_focus") or digest.get("goal_summary")
    else:
        raw_findings = getattr(digest, "key_findings", None) or getattr(digest, "findings", None) or ()
        raw_unknowns = getattr(digest, "unknowns", None) or getattr(digest, "open_questions", None) or ()
        summary = (
            getattr(digest, "summary", None)
            or getattr(digest, "current_focus", None)
            or getattr(digest, "goal_summary", None)
        )

    findings: list[str] = []
    if isinstance(raw_findings, (list, tuple)):
        for item in raw_findings:
            cleaned = _clean_text(item, max_chars=140)
            if cleaned and cleaned not in findings:
                findings.append(cleaned)

    unknowns: list[str] = []
    if isinstance(raw_unknowns, (list, tuple)):
        for item in raw_unknowns:
            if isinstance(item, str):
                cleaned = _clean_text(item, max_chars=140)
                if cleaned and cleaned not in unknowns:
                    unknowns.append(cleaned)
                continue
            item_summary = (
                item.get("summary") if isinstance(item, Mapping) else getattr(item, "summary", None)
            )
            item_status_raw = (
                item.get("status") if isinstance(item, Mapping) else getattr(item, "status", "open")
            )
            item_status = str(getattr(item_status_raw, "value", item_status_raw) or "open").strip().lower()
            item_res = (
                item.get("resolution_summary")
                if isinstance(item, Mapping)
                else getattr(item, "resolution_summary", None)
            )
            clean_summary = _clean_text(item_summary, max_chars=120)
            if not clean_summary:
                continue
            if item_status == "resolved":
                clean_res = _clean_text(item_res, max_chars=100)
                entry_text = f"{clean_summary}: {clean_res}" if clean_res else clean_summary
                if entry_text not in findings:
                    findings.append(entry_text)
            elif clean_summary not in unknowns:
                unknowns.append(clean_summary)

    if not findings and isinstance(summary, str) and summary.strip():
        cleaned_summary = _clean_text(summary, max_chars=160)
        if cleaned_summary:
            findings.append(cleaned_summary)

    return tuple(findings[-MAX_RESEARCH_FINDINGS:]), tuple(unknowns[-MAX_RESEARCH_UNKNOWNS:])


def _collect_pending_clarifications(
    task: Any,
    task_manager: Any,
    *,
    logger: logging.Logger = _LOGGER,
) -> tuple[str, ...]:
    task_id = str(getattr(task, "task_id", "") or "").strip()
    if not task_id or task_manager is None or not callable(getattr(task_manager, "get_task_queries", None)):
        return ()
    try:
        queries = list(task_manager.get_task_queries(task_id) or ())
    except Exception as exc:  # noqa: BLE001 - optional clarification read must never break brief assembly
        logger.warning(
            "Failed to read task queries for research brief; omitting pending clarifications. "
            "event=research_brief_clarifications_read_failed task_id=%s error=%s",
            task_id,
            exc,
        )
        return ()
    answered_ids = {
        str(getattr(q, "task_query_id", "") or "").strip()
        for q in queries
        if getattr(q, "query_type", None) == MessageMetaType.RESPONSE
    }
    pending: list[str] = []
    for q in queries:
        if getattr(q, "query_type", None) != MessageMetaType.REQUEST:
            continue
        qid = str(getattr(q, "task_query_id", "") or "").strip()
        if qid and qid in answered_ids:
            continue
        msg = _clean_text(getattr(q, "message", ""), max_chars=120)
        if msg and msg not in pending:
            pending.append(msg)
    return tuple(pending[-MAX_RESEARCH_CLARIFICATIONS:])


def build_research_sources_state(
    *,
    task: Any,
    task_manager: Any = None,
    artifact_repository: Any = None,
    team_id: Optional[str] = None,
    verified_person: Optional[str] = None,
    runtime_budget_summary: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> ResearchSourcesState:
    """Deterministically build a bounded research sources and artifacts snapshot."""
    log = logger or _LOGGER
    if task is None:
        return ResearchSourcesState()

    raw_sources, call_artifacts = _collect_sources_and_call_artifacts(task)
    sources_overflow = max(0, len(raw_sources) - MAX_RESEARCH_SOURCES)
    kept_sources = tuple(raw_sources[-MAX_RESEARCH_SOURCES:])

    all_artifacts = _collect_handoff_and_repo_artifacts(
        task=task,
        artifact_repository=artifact_repository,
        team_id=team_id,
        verified_person=verified_person,
        existing_artifacts=call_artifacts,
        logger=log,
    )
    artifacts_overflow = max(0, len(all_artifacts) - MAX_RESEARCH_ARTIFACTS)
    kept_artifacts = tuple(all_artifacts[-MAX_RESEARCH_ARTIFACTS:])

    findings, open_unknowns = _extract_digest_lists(task)
    pending_clarifications = _collect_pending_clarifications(task, task_manager, logger=log)
    budget_note = _clean_text(runtime_budget_summary, max_chars=120) or None

    return ResearchSourcesState(
        sources=kept_sources,
        sources_overflow=sources_overflow,
        artifacts=kept_artifacts,
        artifacts_overflow=artifacts_overflow,
        findings=findings,
        open_unknowns=open_unknowns,
        pending_clarifications=pending_clarifications,
        budget_note=budget_note,
    )


def _format_source_line(entry: ResearchSourceEntry) -> str:
    tool = sanitize_single_line_metadata(entry.tool, fallback="research", max_chars=32)
    status = sanitize_single_line_metadata(entry.status, fallback="ok", max_chars=20)
    if entry.url:
        target = entry.url
        extra = f" (query: {_clean_text(entry.query, max_chars=60)})" if entry.query else ""
    else:
        target = f"query: {_clean_text(entry.query, max_chars=100)}"
        extra = ""
    note = f" — {_clean_text(entry.note, max_chars=80)}" if entry.note else ""
    return f"- [{tool}: {status}] {target}{extra}{note}"


def _format_artifact_line(entry: ResearchArtifactEntry) -> str:
    aid = sanitize_single_line_metadata(entry.artifact_id, fallback="artifact", max_chars=64)
    label = _clean_text(entry.label or entry.kind, max_chars=64)
    path_part = f" ({entry.path})" if entry.path else ""
    if label and label != aid:
        return f"- {aid}: {label}{path_part}"
    return f"- {aid}{path_part}"


def _fit_section_items(
    heading: str,
    item_lines: Sequence[str],
    *,
    existing_overflow: int,
    try_add: Callable[[Sequence[str]], bool],
) -> None:
    if not item_lines:
        return
    for keep_count in range(len(item_lines), 0, -1):
        omitted = existing_overflow + (len(item_lines) - keep_count)
        block = [heading, *item_lines[-keep_count:]]
        if omitted:
            block.append(f"- (+{omitted} more)")
        if try_add(block):
            return


def render_research_sources_brief(
    state: ResearchSourcesState,
    *,
    max_tokens: int = DEFAULT_RESEARCH_BRIEF_MAX_TOKENS,
    estimate_tokens_fn: Callable[[str], int] = estimate_tokens,
) -> tuple[str, int]:
    """Render a compact, fenced Layer-4 research sources brief strictly within ``max_tokens``."""
    if not state.has_content:
        return "", 0
    budget = max(MIN_RESEARCH_BRIEF_HEADROOM_TOKENS, int(max_tokens or DEFAULT_RESEARCH_BRIEF_MAX_TOKENS))
    open_tag = f'<{RESEARCH_SOURCES_BRIEF_TAG} read_only="true">'
    close_tag = f"</{RESEARCH_SOURCES_BRIEF_TAG}>"

    body_lines: list[str] = []

    def _fenced(lines: Sequence[str]) -> str:
        safe_body = neutralize_fence_tags(neutralize_context_delta_tags("\n".join(lines)))
        return f"{open_tag}\n{safe_body}\n{close_tag}"

    def _try_add(candidate_lines: Sequence[str]) -> bool:
        trial = [*body_lines, *candidate_lines]
        if estimate_tokens_fn(_fenced(trial)) <= budget:
            body_lines.extend(candidate_lines)
            return True
        return False

    if state.pending_clarifications:
        clar_lines = [f"- {_clean_text(c, max_chars=120)}" for c in state.pending_clarifications if c]
        _fit_section_items("Pending clarifications:", clar_lines, existing_overflow=0, try_add=_try_add)

    if state.budget_note:
        _try_add([f"Budget: {_clean_text(state.budget_note, max_chars=120)}"])

    if state.findings:
        finding_lines = [f"- {_clean_text(f, max_chars=140)}" for f in state.findings if f]
        _fit_section_items("Key findings:", finding_lines, existing_overflow=0, try_add=_try_add)

    if state.open_unknowns:
        unknown_lines = [f"- {_clean_text(u, max_chars=140)}" for u in state.open_unknowns if u]
        _fit_section_items("Open unknowns:", unknown_lines, existing_overflow=0, try_add=_try_add)

    if state.sources:
        source_lines = [_format_source_line(s) for s in state.sources]
        _fit_section_items(
            "Visited sources:",
            source_lines,
            existing_overflow=state.sources_overflow,
            try_add=_try_add,
        )

    if state.artifacts:
        artifact_lines = [_format_artifact_line(a) for a in state.artifacts]
        _fit_section_items(
            "Saved research artifacts:",
            artifact_lines,
            existing_overflow=state.artifacts_overflow,
            try_add=_try_add,
        )

    if not body_lines:
        return "", 0
    rendered = _fenced(body_lines)
    return rendered, estimate_tokens_fn(rendered)


__all__ = [
    "DEFAULT_RESEARCH_BRIEF_MAX_TOKENS",
    "MIN_RESEARCH_BRIEF_HEADROOM_TOKENS",
    "ResearchArtifactEntry",
    "ResearchSourceEntry",
    "ResearchSourcesState",
    "build_research_sources_state",
    "render_research_sources_brief",
    "sanitize_research_url",
]
