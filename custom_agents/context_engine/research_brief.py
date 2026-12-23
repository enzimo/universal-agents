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

from custom_agents.context_engine._git_workspace import is_within_roots
from custom_agents.context_engine.layer2_snapshot import neutralize_context_delta_tags
from custom_agents.token_estimation import estimate_tokens
from custom_agents.turn_provenance import RESEARCH_SOURCES_BRIEF_TAG, neutralize_fence_tags
from custom_agents.turn_work_notes import (
    TURN_WORK_EVENT,
    is_research_tool_name,
    redact_coding_text,
    sanitize_research_url as _sanitize_research_url,
)
from custom_agents.verified_sender import sanitize_single_line_metadata
from custom_messages.enums import MessageMetaType
from ua_kernel.instance_layout import WorkspaceScope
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
    inspect_tool: str = ""


@dataclass(frozen=True)
class ResearchSourcesState:
    """Bounded deterministic snapshot of research sources, artifacts, and open questions."""

    sources: tuple[ResearchSourceEntry, ...] = ()
    sources_overflow: int = 0
    artifacts: tuple[ResearchArtifactEntry, ...] = ()
    artifacts_overflow: int = 0
    current_focus: Optional[str] = None
    findings: tuple[str, ...] = ()
    open_unknowns: tuple[str, ...] = ()
    pending_clarifications: tuple[str, ...] = ()
    budget_note: Optional[str] = None

    @property
    def has_content(self) -> bool:
        return bool(
            self.sources
            or self.artifacts
            or self.current_focus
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


def _clean_exact_path(raw: str) -> str:
    """Return ``raw`` unchanged only when strictly printable and single-line (never truncating)."""
    cleaned = str(raw or "").strip()
    if not cleaned or not cleaned.isprintable():
        return ""
    if sanitize_single_line_metadata(cleaned, fallback="", max_chars=len(cleaned) + 1) != cleaned:
        return ""
    if "<" in cleaned or ">" in cleaned:
        return ""
    return cleaned


def _safe_artifact_rel_path(
    raw_path: object,
    *,
    scope: Optional[WorkspaceScope] = None,
    tool_results_dir: Optional[Path] = None,
) -> tuple[str, str]:
    """Return ``(inspect_tool, exact_path)`` without ever truncating paths or leaking unrelated host paths."""
    cleaned = str(raw_path or "").strip()
    if not cleaned or "\x00" in cleaned:
        return "", ""
    p = Path(cleaned)
    if p.is_absolute():
        if tool_results_dir is not None:
            try:
                resolved_tr = tool_results_dir.resolve()
                if is_within_roots(p, (resolved_tr,)):
                    exact = _clean_exact_path(str(p.resolve()))
                    return ("inspect_tool_result_artifact", exact) if exact else ("", "")
            except OSError:
                pass
        if scope is not None and is_within_roots(p, scope.roots):
            try:
                exact_rel = _clean_exact_path(str(p.resolve().relative_to(scope.home.resolve())))
                return ("web_artifact_inspect", exact_rel) if exact_rel else ("", "")
            except ValueError:
                pass
        return "", ""
    if ".." in p.parts:
        return "", ""
    exact = _clean_exact_path(cleaned)
    return ("", exact) if exact else ("", "")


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
    *,
    scope: Optional[WorkspaceScope] = None,
    tool_results_dir: Optional[Path] = None,
) -> tuple[list[ResearchSourceEntry], list[ResearchArtifactEntry]]:
    sources_by_key: dict[tuple[str, str], ResearchSourceEntry] = {}
    artifacts_by_id: dict[str, ResearchArtifactEntry] = {}

    history = getattr(task, "execution_history", None) or ()
    for entry in history:
        details = getattr(entry, "details", None)
        if not isinstance(details, Mapping):
            continue
        event = str(details.get("event") or "").strip()
        if event != TURN_WORK_EVENT:
            continue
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
            is_research_tool = is_research_tool_name(tool_name) or bool(call.get("urls"))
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
            raw_artifact_paths = call.get("artifact_paths") or ()
            first_tool, first_rel_path = ("", "")
            if isinstance(raw_artifact_paths, list) and raw_artifact_paths:
                first_tool, first_rel_path = _safe_artifact_rel_path(
                    raw_artifact_paths[0],
                    scope=scope,
                    tool_results_dir=tool_results_dir,
                )
            for raw_aid in call.get("artifact_ids") or ():
                if isinstance(raw_aid, str) and raw_aid.strip():
                    clean_aid = sanitize_single_line_metadata(raw_aid, fallback="", max_chars=80)
                    if clean_aid:
                        artifacts_by_id[clean_aid] = ResearchArtifactEntry(
                            artifact_id=clean_aid,
                            label=tool_name,
                            kind=tool_name,
                            path=first_rel_path,
                            inspect_tool=first_tool,
                        )

    return list(sources_by_key.values()), list(artifacts_by_id.values())


def _collect_handoff_and_repo_artifacts(
    *,
    task: Any,
    artifact_repository: Any,
    team_id: Optional[str],
    verified_person: Optional[str],
    scope: Optional[WorkspaceScope],
    tool_results_dir: Optional[Path],
    existing_artifacts: Sequence[ResearchArtifactEntry],
    logger: logging.Logger,
) -> list[ResearchArtifactEntry]:
    by_id: dict[str, ResearchArtifactEntry] = {}

    handoff = getattr(task, "worker_handoff_packet", None)
    for handle in getattr(handoff, "artifact_handles", None) or ():
        aid = sanitize_single_line_metadata(getattr(handle, "artifact_id", ""), fallback="", max_chars=80)
        if not aid:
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
        inspect_tool, rel_path = _safe_artifact_rel_path(
            getattr(handle, "storage_path", ""),
            scope=scope,
            tool_results_dir=tool_results_dir,
        )
        by_id[aid] = ResearchArtifactEntry(
            artifact_id=aid,
            label=label,
            kind=kind,
            path=rel_path,
            inspect_tool=inspect_tool,
        )

    for item in existing_artifacts:
        by_id[item.artifact_id] = item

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
            # list_artifacts returns newest rows first; fetch enough to preserve newest items cleanly.
            rows = artifact_repository.list_artifacts(
                team_id=clean_team,
                verified_person_id=clean_person,
                include_team_shared=True,
                states=("active",),
                source_task_id=clean_task_id,
                limit=50,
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
        # Reverse to oldest-to-newest so trailing [-MAX_RESEARCH_ARTIFACTS:] always keeps the newest results.
        for row in reversed(list(rows or ())):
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
            source_tool = sanitize_single_line_metadata(
                getattr(row, "source_tool_name", ""),
                fallback="",
                max_chars=40,
            )
            kind = sanitize_single_line_metadata(
                getattr(row, "artifact_kind", ""),
                fallback="",
                max_chars=40,
            )
            inspect_tool, rel_path = _safe_artifact_rel_path(
                getattr(row, "storage_path", ""),
                scope=scope,
                tool_results_dir=tool_results_dir,
            )
            label = source_tool or kind or rel_path or aid
            # Refresh order so newest repository rows always sit at the tail of by_id.
            by_id.pop(aid, None)
            by_id[aid] = ResearchArtifactEntry(
                artifact_id=aid,
                label=label,
                kind=kind,
                path=rel_path,
                inspect_tool=inspect_tool,
            )

    return list(by_id.values())


def _extract_digest_state(task: Any) -> tuple[Optional[str], tuple[str, ...], tuple[str, ...]]:
    """Extract current focus, resolved unknowns (findings), and open unknowns from ExecutionDigest."""
    digest = getattr(task, "execution_digest", None)
    if digest is None:
        return None, (), ()

    raw_focus = getattr(digest, "current_focus", None) or getattr(digest, "goal_summary", None)
    current_focus = _clean_text(raw_focus, max_chars=140) or None

    raw_unknowns = getattr(digest, "unknowns", None) or ()
    findings: list[str] = []
    unknowns: list[str] = []
    if isinstance(raw_unknowns, (list, tuple)):
        for item in raw_unknowns:
            item_summary = getattr(item, "summary", None)
            item_status_raw = getattr(item, "status", "open")
            item_status = str(getattr(item_status_raw, "value", item_status_raw) or "open").strip().lower()
            item_res = getattr(item, "resolution_summary", None)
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

    return current_focus, tuple(findings[-MAX_RESEARCH_FINDINGS:]), tuple(unknowns[-MAX_RESEARCH_UNKNOWNS:])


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
    scope: Optional[WorkspaceScope] = None,
    tool_results_dir: Optional[Path] = None,
    runtime_budget_summary: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> ResearchSourcesState:
    """Deterministically build a bounded research sources and artifacts snapshot."""
    log = logger or _LOGGER
    if task is None:
        return ResearchSourcesState()

    raw_sources, call_artifacts = _collect_sources_and_call_artifacts(
        task,
        scope=scope,
        tool_results_dir=tool_results_dir,
    )
    sources_overflow = max(0, len(raw_sources) - MAX_RESEARCH_SOURCES)
    kept_sources = tuple(raw_sources[-MAX_RESEARCH_SOURCES:])

    all_artifacts = _collect_handoff_and_repo_artifacts(
        task=task,
        artifact_repository=artifact_repository,
        team_id=team_id,
        verified_person=verified_person,
        scope=scope,
        tool_results_dir=tool_results_dir,
        existing_artifacts=call_artifacts,
        logger=log,
    )
    artifacts_overflow = max(0, len(all_artifacts) - MAX_RESEARCH_ARTIFACTS)
    kept_artifacts = tuple(all_artifacts[-MAX_RESEARCH_ARTIFACTS:])

    current_focus, findings, open_unknowns = _extract_digest_state(task)
    pending_clarifications = _collect_pending_clarifications(task, task_manager, logger=log)
    budget_note = _clean_text(runtime_budget_summary, max_chars=120) or None

    return ResearchSourcesState(
        sources=kept_sources,
        sources_overflow=sources_overflow,
        artifacts=kept_artifacts,
        artifacts_overflow=artifacts_overflow,
        current_focus=current_focus,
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


def _format_artifact_line(entry: ResearchArtifactEntry, *, include_path: bool = True) -> str:
    aid = sanitize_single_line_metadata(entry.artifact_id, fallback="artifact", max_chars=64)
    label = _clean_text(entry.label or entry.kind, max_chars=64)
    if include_path and entry.path and entry.inspect_tool:
        path_part = f" ({entry.inspect_tool}: {entry.path})"
    elif include_path and entry.path:
        path_part = f" ({entry.path})"
    else:
        path_part = ""
    if label and label != aid:
        return f"- {aid}: {label}{path_part}"
    return f"- {aid}{path_part}"


def _fit_section_items(
    heading: str,
    item_lines: Sequence[str],
    *,
    existing_overflow: int,
    try_add: Callable[[Sequence[str]], bool],
) -> bool:
    if not item_lines:
        return False
    for keep_count in range(len(item_lines), 0, -1):
        omitted = existing_overflow + (len(item_lines) - keep_count)
        block = [heading, *item_lines[-keep_count:]]
        if omitted:
            block.append(f"- (+{omitted} more)")
        if try_add(block):
            return True
    return False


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

    if state.current_focus:
        _try_add([f"Current focus: {_clean_text(state.current_focus, max_chars=140)}"])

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
        artifact_lines = [_format_artifact_line(a, include_path=True) for a in state.artifacts]
        if not _fit_section_items(
            "Saved research artifacts:",
            artifact_lines,
            existing_overflow=state.artifacts_overflow,
            try_add=_try_add,
        ):
            # If the full inspectable paths exceed remaining budget, omit path and tool name
            # cleanly instead of ever truncating a path into an unopenable string.
            compact_lines = [_format_artifact_line(a, include_path=False) for a in state.artifacts]
            _fit_section_items(
                "Saved research artifacts:",
                compact_lines,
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
