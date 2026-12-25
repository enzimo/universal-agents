"""Unified four-stage Dream consolidation pipeline for personal longitudinal topic memory.

Integrates with both ``MemReviewAgent`` scheduled sweeps and deduplicated post-compaction
triggers while enforcing strict verified-person isolation, Gate-1 citation verification,
monotonic anti-poisoning provenance, flag-gated non-rolling summary rebuilds (every
``K=5`` touches or on decision/retraction/open-loop/missing flags), ACT-R activation
decay (``active <-> dormant``), closed-loop word-only cue learning, and ``/auth model me``
isolation.

Four stages:
1. Source collection & ephemeral-chatter filtering (verified completed ``human_lead``
   turns only, stripped of recall-loop fences, with deterministic monotonic taint).
2. Non-contiguous topic segmentation, decision/supersession/retraction extraction, and
   Gate-1 citation verification against authoritative turns and stores.
3. Attach-or-create (redirect-safe), merge handling, flag-gated non-rolling synthesis
   from episode summaries (with ``/auth model me`` guard), optional re-embedding, and
   closed-loop rare word-only cue harvesting (untainted user-authored text only).
4. Single-transaction atomic commit via ``DreamTopicRepository.commit_episode_with_turn_guards``
   with optimistic version checks and clean conflict discard, followed by ACT-R decay.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import re
import time
from typing import Any, Literal, Optional

from custom_agents.context_engine.context_profile import (
    TEAM_LEAD_AGENT_TYPE,
    is_worker_conversation_id,
)
from custom_agents.context_engine.topic_state import (
    DEFAULT_TOPIC_KEY,
    StructuredTopicCheckpoint,
    coerce_topic_checkpoint,
    extract_topic_key,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.dream_cue_learning import harvest_word_cues, quantize_embedding_int8
from custom_agents.dream_recall_ranker import DreamRecallRanker
from custom_agents.turn_provenance import (
    ORIGIN_EXTERNAL_TAINTED,
    extract_person_authored_text,
    is_turn_tainted_or_post_taint,
    normalize_origin_class,
    strip_recall_loop_fences,
)
from storage.conversation_repository import (
    SYSTEM_AUTOMATION_DELIVERY_MODES,
    is_memory_review_turn,
)
from storage.dream_topic_repository import (
    DreamCueInput,
    DreamDecisionMutation,
    DreamDecisionRecord,
    DreamEpisodeRecord,
    DreamTopicRecord,
    DreamTopicRepository,
    SCOPE_KIND_PERSONAL,
    normalize_dream_slug,
    require_personal_scope,
    tokenize_dream_text,
)
from storage.row_codecs import utc_now_iso

logger = logging.getLogger(__name__)

DEFAULT_MAX_TURNS_PER_PASS = 40
DEFAULT_MAX_SECONDS_PER_PASS = 5.0
RESYNTHESIS_TOUCH_THRESHOLD = 5
ACTR_DECAY_EXPONENT = 0.5
DORMANT_ACTIVATION_THRESHOLD = -2.0
ACTIVE_REVIVAL_THRESHOLD = -1.5
ATTACH_BM25_THRESHOLD = 1.8
SEGMENT_JACCARD_THRESHOLD = 0.30

_GENERIC_TAGS = frozenset({"general", "chat", "misc", "other", "question", "help", "thread", "topic"})
_DECISION_KEY_IGNORE_VERBS = frozenset(
    {
        "use", "using", "keep", "keeping", "adopt", "pick", "choose", "run", "running",
        "enable", "disable", "set", "add", "move", "switch", "make", "start", "stop",
        "prefer", "stick", "stay", "go", "with", "for", "the", "to", "on", "in", "by",
    }
)

_EPHEMERAL_UTTERANCES = frozenset(
    {
        "ok",
        "okay",
        "k",
        "kk",
        "thanks",
        "thank you",
        "thx",
        "ty",
        "got it",
        "sounds good",
        "hi",
        "hello",
        "hey",
        "yes",
        "yep",
        "yeah",
        "no",
        "nope",
        "cool",
        "great",
        "sure",
        "nice",
        "awesome",
        "lgtm",
        "perfect",
        "cheers",
        "bye",
        "done",
        "alright",
        "all right",
        "understood",
        "noted",
        "roger",
        "ack",
    }
)

_UNICODE_EXPLICIT_TOPIC_RE = re.compile(
    r"(?:^|\n)\s*(?:topic|workstream|project|service|component)\s*[:=]\s*([^\n,;!?]{2,80})",
    re.IGNORECASE,
)
_RETRACTION_RE = re.compile(
    r"(?i)\b(?:cancel(?:led|ed)?|retract(?:ed)?|withdraw(?:n)?|drop(?:ped)?|scratch(?:ed)?|"
    r"abandon(?:ed)?|revert(?:ed)?|never\s+mind|don['’]t\s+use|do\s+not\s+use|"
    r"no\s+longer\s+use|stop\s+using)\s+([^\n.!?]{2,140})"
)
_CHANGED_FROM_TO_RE = re.compile(
    r"(?i)\b(?:changed?|switch(?:ed)?|updat(?:ed)?|mov(?:ed)?)\s+"
    r"([^\s,:;!?=]{2,48})\s+from\s+([^\n,;!?]{1,60}?)\s+to\s+([^\n.!?]{1,80})"
)
_INSTEAD_OF_USE_RE = re.compile(
    r"(?i)\binstead\s+of\s+([^\n,;!?]{2,60}?)\s*,?\s*(?:let['’]s\s+)?use\s+([^\n.!?]{2,80})"
)
_DECISION_PREFIX_RE = re.compile(
    r"(?i)(?:^|\n|[.!?]\s+)(?:we\s+decided(?:\s+to)?|decision\s*:|going\s+forward\s*[:,]?|"
    r"let['’]s\s+use|switch(?:ed|ing)?\s+to)\s+([^\n.!?]{3,140})"
)
_USE_X_FOR_Y_RE = re.compile(
    r"(?i)\buse\s+([^\n,;!?]{2,60}?)\s+for\s+(?:the\s+)?([^\n.,;!?]{2,48})"
)
_KV_DECISION_RE = re.compile(
    r"(?:^|[\s,;])([A-Za-z][A-Za-z0-9_.-]{1,36})\s*=\s*([A-Za-z0-9_./:-]{1,64})"
)
_OPEN_LOOP_RE = re.compile(
    r"(?i)(?:^|\n|[.!?]\s+)(?:todo\s*:|next\s+step\s*:|blocked\s+on\s*:?|need\s+to\s+)([^\n.!?]{4,160})"
)
_CITE_TURN_RE = re.compile(r"(?i)\bturn\s+#?(\d{1,6})\b")
_CITE_OBJ_RE = re.compile(r"\bobj:([A-Za-z0-9_-]{3,64})\b")
_CITE_KB_RE = re.compile(r"\bkb:([A-Za-z0-9_./-]{2,80})\b")
_CITE_SCHED_RE = re.compile(r"\bsched:([A-Za-z0-9_-]{3,64})\b")
_SENTENCE_BREAK_RE = re.compile(r"(?:[.!?]+(?:\s+|$)|\n+)")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]+", re.UNICODE)


@dataclass(frozen=True)
class ExtractedDecision:
    decision_key: str
    decision_text: str
    action: Literal["active", "supersede", "retract"]
    retraction_reason: Optional[str] = None
    target_decision_text: Optional[str] = None
    source_conversation_id: str = ""
    source_turn_index: int = 0
    valid_from_utc: Optional[str] = None


@dataclass(frozen=True)
class ExtractedCitations:
    conversation_ids: tuple[str, ...] = ()
    turn_indices: tuple[int, ...] = ()
    artifact_paths: tuple[str, ...] = ()
    objective_ids: tuple[str, ...] = ()
    kb_page_refs: tuple[str, ...] = ()
    schedule_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedDreamSegment:
    topic_key: str
    title: str
    turn_indices: tuple[int, ...]
    episode_summary: str
    decisions: tuple[ExtractedDecision, ...] = ()
    open_loops: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    cited_refs: ExtractedCitations = ExtractedCitations()
    merge_into_topic_id: Optional[str] = None


@dataclass(frozen=True)
class DreamConsolidationPassResult:
    owner_scope_key: str
    conversations_processed: int = 0
    turns_processed: int = 0
    turns_skipped_ephemeral: int = 0
    turns_skipped_ineligible: int = 0
    episodes_committed: int = 0
    topics_created: int = 0
    topics_updated: int = 0
    topics_resynthesized: int = 0
    topics_merged: int = 0
    cues_recorded: int = 0
    decisions_recorded: int = 0
    commit_conflicts: int = 0
    breadcrumbs: tuple[dict[str, Any], ...] = ()
    truncated_by_budget: bool = False
    used_own_model: bool = False
    skipped_team_model_for_own_model_user: bool = False


SummarySynthesizer = Callable[[Sequence[str], str, Sequence[str]], str]
OwnModelChecker = Callable[[str, str], Any]
EmbeddingFn = Callable[[str], Optional[Sequence[float]]]
CitationIdLoader = Callable[[str, str], Collection[str]]


# -- Provenance, Anti-Poisoning & Eligibility Helpers -----------------------------------


def can_promote_dream_to_pinned_memory(
    topic: DreamTopicRecord,
    episode: Optional[DreamEpisodeRecord] = None,
) -> bool:
    """Hard deterministic anti-poisoning gate: tainted topics/episodes can NEVER promote to coremem/usermem."""

    if topic.external_content_tainted:
        return False
    if episode is not None and episode.external_content_tainted:
        return False
    return True


def is_eligible_dream_turn(
    turn: Mapping[str, Any],
    *,
    thread: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True strictly for completed, unconsolidated, verified ``human_lead`` turns."""

    conv_id = str(turn.get("conversation_id") or (thread or {}).get("conversation_id") or "").strip()
    if not conv_id or is_worker_conversation_id(conv_id):
        return False
    owner = str(
        turn.get("owner_canonical_user_id") or (thread or {}).get("owner_canonical_user_id") or ""
    ).strip()
    if not owner:
        return False
    if str(turn.get("task_status") or "").strip().lower() != "completed":
        return False
    if turn.get("dream_consolidated_at_utc") is not None:
        return False
    if is_memory_review_turn(turn):
        return False
    delivery_mode = str(turn.get("delivery_mode") or "").strip()
    if delivery_mode in SYSTEM_AUTOMATION_DELIVERY_MODES:
        return False
    req_type = str(turn.get("requester_type") or "").strip().lower()
    if req_type and req_type != "user_req":
        return False
    for raw_agent_type in (
        turn.get("owner_named_agent_type"),
        (thread or {}).get("owner_named_agent_type"),
    ):
        agent_type = str(raw_agent_type or "").strip()
        if agent_type and agent_type != TEAM_LEAD_AGENT_TYPE:
            return False
    return True


def _is_turn_tainted(turn: Mapping[str, Any], *, earliest_tainted_turn: Optional[int]) -> tuple[bool, tuple[str, ...]]:
    sources: list[str] = []
    if bool(turn.get("external_content_tainted")):
        sources.append("turn_external_taint")
    origin = normalize_origin_class(turn.get("origin_class"))
    if origin == ORIGIN_EXTERNAL_TAINTED:
        sources.append("origin_external_tainted")
    if is_turn_tainted_or_post_taint(turn, earliest_tainted_turn=earliest_tainted_turn):
        if not sources:
            sources.append("post_taint_turn")
    if turn.get("taint_sources"):
        raw_src = turn.get("taint_sources")
        if isinstance(raw_src, (list, tuple)):
            for item in raw_src:
                clean = str(item or "").strip()
                if clean and clean not in sources:
                    sources.append(clean)
    return bool(sources), tuple(sources)


def _clean_user_text(turn: Mapping[str, Any]) -> str:
    raw = extract_person_authored_text(turn)
    if not raw:
        raw = strip_recall_loop_fences(str(turn.get("problem_text") or ""))
    # Preserve line boundaries so explicit 'topic: ...' headers and multi-line sentences stay intact.
    lines = [" ".join(line.split()) for line in str(raw or "").splitlines()]
    return "\n".join(line for line in lines if line).strip()


def is_ephemeral_chatter_turn(
    turn: Mapping[str, Any],
    *,
    turn_tags: Sequence[str] = (),
) -> bool:
    """Return True when a turn is trivial acknowledgement chatter with no durable topic substance."""

    user_text = _clean_user_text(turn)
    if not user_text:
        return True
    non_generic_tags = [
        str(t).strip().casefold()
        for t in turn_tags
        if str(t).strip() and str(t).strip().casefold() not in _GENERIC_TAGS
    ]
    if non_generic_tags:
        return False
    if turn.get("tool_artifact_manifest") or turn.get("artifact_summary"):
        return False
    folded = " ".join(_PUNCT_STRIP_RE.sub(" ", user_text.casefold()).split()).strip()
    if not folded or folded in _EPHEMERAL_UTTERANCES:
        return True
    tokens = tokenize_dream_text(user_text)
    if not tokens and len(folded) <= 12:
        return True
    return False


# -- ACT-R Activation Decay -------------------------------------------------------------


def _parse_iso_utc(value: Optional[str]) -> Optional[datetime]:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_actr_activation(
    touch_timestamps_utc: Sequence[str],
    *,
    now_utc: Optional[str] = None,
    decay: float = ACTR_DECAY_EXPONENT,
) -> float:
    """Compute ACT-R base-level activation ``B = ln(sum(max(age_hours, 0.25)^(-d)))``."""

    now_dt = _parse_iso_utc(now_utc) or datetime.now(timezone.utc)
    total = 0.0
    for ts in touch_timestamps_utc:
        dt = _parse_iso_utc(ts)
        if dt is None:
            continue
        age_hours = max((now_dt - dt).total_seconds() / 3600.0, 0.25)
        total += age_hours ** (-float(decay))
    if total <= 0.0:
        return -10.0
    return math.log(total)


# -- Stage 2: Deterministic Extraction & Gate-1 Citation Verification -------------------


def _norm_decision_text(text: str) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _extract_turn_decisions(
    *,
    conversation_id: str,
    turn_index: int,
    user_text: str,
    valid_from_utc: Optional[str],
    active_by_key: dict[str, str],
) -> list[ExtractedDecision]:
    """Extract active, superseded, and targeted retraction decisions from sanitized person text."""

    results: list[ExtractedDecision] = []
    seen_pairs: set[tuple[str, str, str]] = set()

    def _emit(
        *,
        key: str,
        text: str,
        action: Literal["active", "supersede", "retract"],
        retraction_reason: Optional[str] = None,
        target_text: Optional[str] = None,
    ) -> None:
        clean_key = normalize_dream_slug(key, fallback="decision")
        clean_text = " ".join(str(text or "").split()).strip()[:200]
        if not clean_text:
            return
        sig = (clean_key, action, _norm_decision_text(clean_text))
        if sig in seen_pairs:
            return
        seen_pairs.add(sig)
        results.append(
            ExtractedDecision(
                decision_key=clean_key,
                decision_text=clean_text,
                action=action,
                retraction_reason=retraction_reason,
                target_decision_text=target_text,
                source_conversation_id=conversation_id,
                source_turn_index=turn_index,
                valid_from_utc=valid_from_utc,
            )
        )
        if action == "retract":
            if target_text is None or _norm_decision_text(active_by_key.get(clean_key, "")) == _norm_decision_text(
                target_text
            ):
                active_by_key.pop(clean_key, None)
        else:
            active_by_key[clean_key] = clean_text

    def _match_active_decision_key(fragment: str) -> tuple[Optional[str], Optional[str]]:
        frag_slug = normalize_dream_slug(fragment, fallback="")
        if frag_slug and frag_slug in active_by_key:
            return frag_slug, active_by_key[frag_slug]
        frag_tokens = set(tokenize_dream_text(fragment))
        if not frag_tokens:
            return None, None
        best_key: Optional[str] = None
        best_overlap = 0
        for dkey in sorted(active_by_key):
            cand_tokens = set(tokenize_dream_text(f"{dkey} {active_by_key[dkey]}"))
            overlap = len(frag_tokens & cand_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_key = dkey
        if best_key is not None and best_overlap >= 1:
            return best_key, active_by_key[best_key]
        return None, None

    for sentence in _SENTENCE_BREAK_RE.split(user_text):
        sent = sentence.strip()
        if not sent:
            continue

        # 1. Retraction cues (checked first so cancelled choices never get re-asserted).
        ret_match = _RETRACTION_RE.search(sent)
        if ret_match:
            frag = ret_match.group(1).strip(" .,;:")
            matched_key, matched_text = _match_active_decision_key(frag)
            if matched_key is not None and matched_text is not None:
                _emit(
                    key=matched_key,
                    text=f"Retract {matched_text}",
                    action="retract",
                    retraction_reason=sent[:180],
                    target_text=matched_text,
                )
            else:
                inferred_key = normalize_dream_slug(frag.split()[0] if frag.split() else frag, fallback="decision")
                _emit(
                    key=inferred_key,
                    text=f"Retract {frag}",
                    action="retract",
                    retraction_reason=sent[:180],
                    target_text=None,
                )
            continue

        # 2. "changed/switched <key> from <old> to <new>"
        cft_match = _CHANGED_FROM_TO_RE.search(sent)
        if cft_match:
            raw_key = cft_match.group(1).strip()
            new_val = cft_match.group(3).strip(" .,;:")
            dkey = normalize_dream_slug(raw_key, fallback="decision")
            dtext = f"Use {new_val} for {raw_key}"
            prior = active_by_key.get(dkey)
            act: Literal["active", "supersede"] = (
                "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(dtext) else "active"
            )
            _emit(key=dkey, text=dtext, action=act)
            continue

        # 3. "instead of <old>, use <new>"
        inst_match = _INSTEAD_OF_USE_RE.search(sent)
        if inst_match:
            old_frag = inst_match.group(1).strip()
            new_val = inst_match.group(2).strip(" .,;:")
            matched_key, _ = _match_active_decision_key(old_frag)
            dkey = matched_key or normalize_dream_slug(old_frag.split()[0] if old_frag.split() else "choice")
            dtext = f"Use {new_val}"
            prior = active_by_key.get(dkey)
            act = "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(dtext) else "active"
            _emit(key=dkey, text=dtext, action=act)
            continue

        # 4. "use <X> for <Y>"
        uf_match = _USE_X_FOR_Y_RE.search(sent)
        if uf_match:
            val = uf_match.group(1).strip(" .,;:")
            raw_key = uf_match.group(2).strip(" .,;:")
            dkey = normalize_dream_slug(raw_key, fallback="decision")
            dtext = f"Use {val} for {raw_key}"
            prior = active_by_key.get(dkey)
            act = "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(dtext) else "active"
            _emit(key=dkey, text=dtext, action=act)
            continue

        # 5. "we decided ..." / "decision: ..." / "going forward ..." / "let's use ..." / "switch to ..."
        dec_match = _DECISION_PREFIX_RE.search(sent)
        if dec_match:
            stmt = dec_match.group(1).strip(" .,;:")
            matched_key, _ = _match_active_decision_key(stmt)
            if matched_key is None:
                stmt_toks = [t for t in tokenize_dream_text(stmt) if t not in _DECISION_KEY_IGNORE_VERBS]
                matched_key = normalize_dream_slug(stmt_toks[0] if stmt_toks else stmt, fallback="decision")
            prior = active_by_key.get(matched_key)
            act = "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(stmt) else "active"
            _emit(key=matched_key, text=stmt, action=act)
            continue

        # 6. Explicit key=value parameters
        for kv_match in _KV_DECISION_RE.finditer(sent):
            raw_key = kv_match.group(1).strip()
            raw_val = kv_match.group(2).strip(" .,;:")
            if raw_key.casefold() in {"http", "https", "topic", "workstream", "project", "service"}:
                continue
            dkey = normalize_dream_slug(raw_key, fallback="decision")
            dtext = f"{raw_key}={raw_val}"
            prior = active_by_key.get(dkey)
            act = "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(dtext) else "active"
            _emit(key=dkey, text=dtext, action=act)

    return results


def _extract_open_loops(user_text: str) -> list[str]:
    loops: list[str] = []
    for match in _OPEN_LOOP_RE.finditer(user_text):
        item = " ".join(match.group(1).split()).strip(" .,;:")
        if item and item not in loops:
            loops.append(item[:160])
    for line in user_text.splitlines():
        stripped = line.strip()
        if stripped.endswith("?") and len(stripped) >= 8 and stripped not in loops:
            loops.append(stripped[:160])
    return loops[:8]


def _extract_raw_citations(
    conversation_id: str,
    turns: Sequence[Mapping[str, Any]],
) -> ExtractedCitations:
    turn_indices: set[int] = set()
    artifact_paths: list[str] = []
    objective_ids: list[str] = []
    kb_refs: list[str] = []
    schedule_ids: list[str] = []

    for turn in turns:
        t_idx = int(turn.get("turn_index") or 0)
        if t_idx > 0:
            turn_indices.add(t_idx)
        for art in turn.get("tool_artifact_manifest") or turn.get("artifact_summary") or ():
            if isinstance(art, Mapping):
                path = str(art.get("storage_path") or art.get("path") or "").strip()
                if path and path not in artifact_paths:
                    artifact_paths.append(path)
        text = _clean_user_text(turn)
        for m in _CITE_TURN_RE.finditer(text):
            turn_indices.add(int(m.group(1)))
        for m in _CITE_OBJ_RE.finditer(text):
            oid = m.group(1).strip()
            if oid not in objective_ids:
                objective_ids.append(oid)
        for m in _CITE_KB_RE.finditer(text):
            kref = m.group(1).strip()
            if kref not in kb_refs:
                kb_refs.append(kref)
        for m in _CITE_SCHED_RE.finditer(text):
            sid = m.group(1).strip()
            if sid not in schedule_ids:
                schedule_ids.append(sid)

    return ExtractedCitations(
        conversation_ids=(conversation_id,),
        turn_indices=tuple(sorted(turn_indices)),
        artifact_paths=tuple(artifact_paths),
        objective_ids=tuple(objective_ids),
        kb_page_refs=tuple(kb_refs),
        schedule_ids=tuple(schedule_ids),
    )


def verify_segment_citations_gate1(
    citations: ExtractedCitations,
    *,
    conversation_id: str,
    authoritative_turn_indices: Collection[int],
    authoritative_artifact_paths: Collection[str],
    valid_objective_ids: Optional[Collection[str]] = None,
    valid_kb_refs: Optional[Collection[str]] = None,
    valid_schedule_ids: Optional[Collection[str]] = None,
) -> ExtractedCitations:
    """Gate-1 verification: strip every citation not backed by authoritative turns or stores."""

    auth_turns = {int(t) for t in authoritative_turn_indices if int(t) > 0}
    auth_arts = {str(p).strip() for p in authoritative_artifact_paths if str(p).strip()}
    auth_objs = {str(x).strip() for x in (valid_objective_ids or ()) if str(x).strip()}
    auth_kbs = {str(x).strip() for x in (valid_kb_refs or ()) if str(x).strip()}
    auth_scheds = {str(x).strip() for x in (valid_schedule_ids or ()) if str(x).strip()}

    return ExtractedCitations(
        conversation_ids=(conversation_id,) if conversation_id else (),
        turn_indices=tuple(sorted(t for t in citations.turn_indices if t in auth_turns)),
        artifact_paths=tuple(p for p in citations.artifact_paths if p in auth_arts),
        objective_ids=tuple(o for o in citations.objective_ids if o in auth_objs),
        kb_page_refs=tuple(k for k in citations.kb_page_refs if k in auth_kbs),
        schedule_ids=tuple(s for s in citations.schedule_ids if s in auth_scheds),
    )


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return float(len(a & b)) / float(union) if union else 0.0


def _resolve_turn_segment_key(
    *,
    turn: Mapping[str, Any],
    user_text: str,
    turn_tags: Sequence[str],
    checkpoint: Optional[StructuredTopicCheckpoint],
    open_segments: Mapping[str, set[str]],
    ranker: DreamRecallRanker,
    team_id: str,
    owner_scope_key: str,
    thread: Mapping[str, Any],
    thread_tags: Sequence[str],
) -> tuple[str, str]:
    """Resolve ``(topic_key, display_title)`` for one substantive turn by deterministic priority."""

    t_idx = int(turn.get("turn_index") or 0)

    # Priority 1: Explicit domain turn tag (excluding noisy generic tags).
    for raw_tag in turn_tags:
        clean = str(raw_tag or "").strip()
        if clean and clean.casefold() not in _GENERIC_TAGS:
            return normalize_dream_slug(clean), clean

    # Priority 2: Unicode-aware explicit "topic:/workstream:/project:/service:" header on the turn itself.
    hdr = _UNICODE_EXPLICIT_TOPIC_RE.search(user_text)
    if hdr:
        raw_title = hdr.group(1).strip(" .,;:-")
        if raw_title:
            return normalize_dream_slug(raw_title), raw_title

    # Priority 3a: Compacted StructuredTopicCheckpoint topic covering turn_index.
    if checkpoint is not None and checkpoint.topics:
        for tkey, tstate in checkpoint.topics.items():
            if tkey == DEFAULT_TOPIC_KEY:
                continue
            covered = (
                tstate.last_turn_index == t_idx
                or any(int(d.turn_index) == t_idx for d in tstate.decisions)
                or any(int(c.turn_index) == t_idx for c in tstate.unconfirmed_changes)
            )
            if covered:
                title = str(tstate.title or tkey).strip()
                return normalize_dream_slug(tkey), title

    # Priority 3b: Deterministic explicit topic extraction from topic_state.
    ts_key = extract_topic_key(turn, turn_tags=turn_tags, known_topics=list(open_segments.keys()))
    if ts_key and ts_key != DEFAULT_TOPIC_KEY:
        return normalize_dream_slug(ts_key), ts_key.replace("-", " ").title()

    # Priority 4a: Lexical overlap against already-open segments in this conversation.
    turn_tokens = set(tokenize_dream_text(user_text))
    if turn_tokens and open_segments:
        best_seg: Optional[str] = None
        best_jac = 0.0
        for skey in sorted(open_segments):
            jac = _jaccard(turn_tokens, open_segments[skey])
            if jac >= SEGMENT_JACCARD_THRESHOLD and jac > best_jac:
                best_jac = jac
                best_seg = skey
        if best_seg is not None:
            return best_seg, best_seg.replace("-", " ").title()

    # Priority 4b: Existing owner topic match via DreamRecallRanker.
    if turn_tokens:
        recall = ranker.rank(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            query=user_text[:300],
            limit=3,
        )
        if recall.candidates and recall.candidates[0].bm25_score >= ATTACH_BM25_THRESHOLD:
            top_topic = recall.candidates[0].topic
            return top_topic.slug, top_topic.title

    # Priority 5: Thread-level domain tag or normalized subject_preview.
    for raw_tag in thread_tags:
        clean = str(raw_tag or "").strip()
        if clean and clean.casefold() not in _GENERIC_TAGS:
            return normalize_dream_slug(clean), clean
    subj = str(thread.get("subject_preview") or "").strip()
    if subj:
        return normalize_dream_slug(subj), subj[:80]
    first_toks = tokenize_dream_text(user_text)[:4]
    fallback_title = " ".join(first_toks) if first_toks else user_text[:60].strip()
    return normalize_dream_slug(fallback_title), fallback_title


def _build_deterministic_episode_summary(
    *,
    title: str,
    turns: Sequence[Mapping[str, Any]],
    tainted: bool,
    decisions: Sequence[ExtractedDecision],
) -> str:
    """Build a concise deterministic episode summary without copying tainted assistant output."""

    snippets: list[str] = []
    for turn in turns[:6]:
        u_txt = _clean_user_text(turn)
        if u_txt:
            snippets.append(u_txt[:140])
        if not tainted:
            ans = strip_recall_loop_fences(str(turn.get("turn_summary_text") or "")).strip()
            if ans and ans not in snippets:
                snippets.append(ans[:120])
    body = "; ".join(snippets)[:500]
    if not body and decisions:
        body = "; ".join(d.decision_text for d in decisions[:3])[:300]
    return body or title


def _build_deterministic_nonrolling_summary(episode_summaries: Sequence[str]) -> str:
    """Build a deterministic non-rolling topic summary strictly from episode summaries."""

    clean = [str(s or "").strip() for s in episode_summaries if str(s or "").strip()]
    return " | ".join(clean[-6:])[:1200]


# -- Unified Four-Stage Pipeline Runtime ------------------------------------------------


class DreamConsolidationRuntime:
    """Unified four-stage Dream consolidation runtime shared by MemReview sweeps and compaction."""

    def __init__(
        self,
        *,
        dream_repository: DreamTopicRepository,
        ranker: DreamRecallRanker,
        conversation_store: ConversationStore,
        resynthesis_touch_threshold: int = RESYNTHESIS_TOUCH_THRESHOLD,
        max_turns_per_pass: int = DEFAULT_MAX_TURNS_PER_PASS,
        max_seconds_per_pass: float = DEFAULT_MAX_SECONDS_PER_PASS,
        team_synthesizer: Optional[SummarySynthesizer] = None,
        own_model_synthesizer: Optional[SummarySynthesizer] = None,
        own_model_checker: Optional[OwnModelChecker] = None,
        embedder: Optional[EmbeddingFn] = None,
        valid_objective_ids_loader: Optional[CitationIdLoader] = None,
        valid_kb_refs_loader: Optional[CitationIdLoader] = None,
        valid_schedule_ids_loader: Optional[CitationIdLoader] = None,
        logger_: Optional[logging.Logger] = None,
    ) -> None:
        self._repo = dream_repository
        self._ranker = ranker
        self._conv_store = conversation_store
        self._resynth_k = max(1, int(resynthesis_touch_threshold or RESYNTHESIS_TOUCH_THRESHOLD))
        self._max_turns = max(1, int(max_turns_per_pass or DEFAULT_MAX_TURNS_PER_PASS))
        self._max_seconds = max(0.1, float(max_seconds_per_pass or DEFAULT_MAX_SECONDS_PER_PASS))
        self._team_synthesizer = team_synthesizer
        self._own_model_synthesizer = own_model_synthesizer
        self._own_model_checker = own_model_checker
        self._embedder = embedder
        self._valid_obj_loader = valid_objective_ids_loader
        self._valid_kb_loader = valid_kb_refs_loader
        self._valid_sched_loader = valid_schedule_ids_loader
        self._logger = logger_ or logger

    def _safe_load_ids(self, loader: Optional[CitationIdLoader], team_id: str, owner: str) -> set[str]:
        if not callable(loader):
            return set()
        try:
            return {str(x).strip() for x in (loader(team_id, owner) or ()) if str(x).strip()}
        except Exception:
            self._logger.warning(
                "event=dream_gate1_id_loader_failed team_id=%s",
                team_id,
                exc_info=True,
            )
            return set()

    def _resolve_target_topic(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        segment: ExtractedDreamSegment,
    ) -> Optional[DreamTopicRecord]:
        """Attach-or-create resolver with redirect resolution and deterministic tie-breaking."""

        # 1. Explicit merge target (redirect-resolved).
        if segment.merge_into_topic_id:
            target = self._repo.get_topic(
                team_id=team_id,
                owner_scope_key=owner_scope_key,
                topic_id=segment.merge_into_topic_id,
                resolve_redirect=True,
            )
            if target is not None and target.status in {"active", "dormant"}:
                return target

        # 2. Exact slug or tag-alias match.
        existing_topics = self._repo.list_topics(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            statuses=("active", "dormant"),
            limit=500,
        )
        by_slug = {t.slug: t for t in existing_topics}
        if segment.topic_key in by_slug:
            return by_slug[segment.topic_key]

        alias_rec = self._repo.resolve_tag_alias(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            alias_tag=segment.topic_key,
        )
        if alias_rec is not None:
            if alias_rec.topic_id:
                aliased = self._repo.get_topic(
                    team_id=team_id,
                    owner_scope_key=owner_scope_key,
                    topic_id=alias_rec.topic_id,
                    resolve_redirect=True,
                )
                if aliased is not None and aliased.status in {"active", "dormant"}:
                    return aliased
            if alias_rec.canonical_tag in by_slug:
                return by_slug[alias_rec.canonical_tag]

        # 3. Ranker match (BM25 >= threshold OR distinctive tag overlap >= 1) with deterministic tie-break.
        if not existing_topics:
            return None
        query = f"{segment.title} {' '.join(segment.tags)} {segment.episode_summary}"[:400]
        recall = self._ranker.rank(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            query=query,
            limit=5,
        )
        seg_tags = {normalize_dream_slug(t, fallback="") for t in segment.tags if str(t or "").strip()}
        seg_tags.discard("")
        qualified: list[tuple[float, int, str, str, DreamTopicRecord]] = []
        for cand in recall.candidates:
            cand_tags = {normalize_dream_slug(t, fallback="") for t in cand.topic.tags}
            tag_overlap = len(seg_tags & cand_tags)
            if cand.bm25_score >= ATTACH_BM25_THRESHOLD or tag_overlap >= 1:
                qualified.append(
                    (
                        -round(cand.score, 12),
                        -tag_overlap,
                        cand.topic.last_active_at_utc,
                        cand.topic.topic_id,
                        cand.topic,
                    )
                )
        if not qualified:
            return None
        # Deterministic tie-break: score DESC, tag_overlap DESC, last_active_at_utc DESC, topic_id ASC.
        qualified.sort(key=lambda item: (item[0], item[1], item[3]))
        best = min(
            qualified,
            key=lambda item: (
                item[0],
                item[1],
                # Reverse ISO string comparison via tuple invert on match ties: prefer more recent, then topic_id ASC.
                tuple(-ord(c) for c in item[2]),
                item[3],
            ),
        )
        return best[4]

    def _synthesize_nonrolling_summary(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        title: str,
        episode_summaries: Sequence[str],
        active_decisions: Sequence[str],
        allow_llm_synthesis: bool,
    ) -> tuple[str, bool, bool]:
        """Run non-rolling summary synthesis strictly from episode summaries, honoring /auth model me.

        Returns ``(summary_text, used_own_model, skipped_team_model_for_own_model_user)``.
        """

        fallback = _build_deterministic_nonrolling_summary(episode_summaries)
        if not allow_llm_synthesis:
            return fallback, False, False

        has_own_model = False
        if callable(self._own_model_checker):
            try:
                has_own_model = self._own_model_checker(team_id, owner_scope_key) is not None
            except Exception:
                # Fail closed: if we cannot verify whether the person configured /auth model me,
                # never send their personal text to the team model!
                self._logger.warning(
                    "event=dream_own_model_check_failed team_id=%s; skipping team synthesizer.",
                    team_id,
                    exc_info=True,
                )
                return fallback, False, True

        if has_own_model:
            if callable(self._own_model_synthesizer):
                try:
                    built = str(
                        self._own_model_synthesizer(episode_summaries, title, active_decisions) or ""
                    ).strip()
                    if built:
                        return built[:1200], True, False
                except Exception:
                    self._logger.warning(
                        "event=dream_own_model_synthesis_failed team_id=%s; falling back to deterministic summary.",
                        team_id,
                        exc_info=True,
                    )
            return fallback, False, True

        if callable(self._team_synthesizer):
            try:
                built = str(self._team_synthesizer(episode_summaries, title, active_decisions) or "").strip()
                if built:
                    return built[:1200], False, False
            except Exception:
                self._logger.warning(
                    "event=dream_team_synthesis_failed team_id=%s; falling back to deterministic summary.",
                    team_id,
                    exc_info=True,
                )
        return fallback, False, False

    def _maybe_embed_card(
        self,
        *,
        title: str,
        summary_text: str,
        tags: Sequence[str],
        active_decisions: Sequence[str],
    ) -> tuple[Any, Any, Any]:
        if not callable(self._embedder):
            return ..., ..., ...
        card_text = " ".join(
            part
            for part in (title, " ".join(tags), " ".join(active_decisions), summary_text)
            if part
        ).strip()
        if not card_text:
            return ..., ..., ...
        try:
            vec = self._embedder(card_text)
            if vec is None:
                return ..., ..., ...
            return quantize_embedding_int8(vec)
        except Exception:
            self._logger.warning("event=dream_card_embed_failed; continuing without embedding.", exc_info=True)
            return ..., ..., ...

    def apply_actr_decay(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        now_utc: Optional[str] = None,
    ) -> int:
        """Recompute ACT-R activation scores and transition ``active <-> dormant`` topics cleanly."""

        clean_team, _scope, clean_owner = require_personal_scope(team_id, owner_scope_key)
        ts = now_utc or utc_now_iso()
        topics = self._repo.list_topics(
            team_id=clean_team,
            owner_scope_key=clean_owner,
            statuses=("active", "dormant"),
            limit=500,
        )
        updated = 0
        for topic in topics:
            episodes = self._repo.list_episodes(
                team_id=clean_team,
                owner_scope_key=clean_owner,
                topic_id=topic.topic_id,
                limit=200,
            )
            touch_ts = [ep.ended_at_utc for ep in episodes] or [topic.last_active_at_utc]
            act = compute_actr_activation(touch_ts, now_utc=ts)
            new_status = topic.status
            if topic.status == "active" and act < DORMANT_ACTIVATION_THRESHOLD:
                new_status = "dormant"
            elif topic.status == "dormant" and act >= ACTIVE_REVIVAL_THRESHOLD:
                new_status = "active"
            if new_status != topic.status or abs(act - topic.activation_score) >= 0.05:
                self._repo.update_topic(
                    team_id=clean_team,
                    owner_scope_key=clean_owner,
                    topic_id=topic.topic_id,
                    status=new_status,
                    activation_score=act,
                    now_utc=ts,
                )
                updated += 1
        return updated

    def consolidate_conversation(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        conversation_id: str,
        allow_llm_synthesis: bool = False,
        max_turns: Optional[int] = None,
        max_seconds: Optional[float] = None,
        now_utc: Optional[str] = None,
    ) -> DreamConsolidationPassResult:
        """Run all four Dream consolidation stages on unconsolidated turns of one conversation."""

        return self.consolidate_owner(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            conversation_id=conversation_id,
            allow_llm_synthesis=allow_llm_synthesis,
            max_turns=max_turns,
            max_seconds=max_seconds,
            now_utc=now_utc,
        )

    def consolidate_owner(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        conversation_id: Optional[str] = None,
        allow_llm_synthesis: bool = False,
        max_turns: Optional[int] = None,
        max_seconds: Optional[float] = None,
        now_utc: Optional[str] = None,
    ) -> DreamConsolidationPassResult:
        """Run bounded four-stage Dream consolidation for one verified owner."""

        clean_team, _scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=SCOPE_KIND_PERSONAL
        )
        turn_budget = max(1, int(max_turns if max_turns is not None else self._max_turns))
        time_budget = max(0.05, float(max_seconds if max_seconds is not None else self._max_seconds))
        deadline = time.monotonic() + time_budget
        ts = now_utc or utc_now_iso()

        # Stage 1: Collect candidate unconsolidated turns.
        raw_candidates = self._conv_store.list_dream_consolidation_candidates(
            owner_canonical_user_id=clean_owner,
            team_id=clean_team,
            conversation_id=conversation_id,
            limit=turn_budget + 1,
        )
        truncated = len(raw_candidates) > turn_budget
        candidates = raw_candidates[:turn_budget]
        if not candidates:
            return DreamConsolidationPassResult(owner_scope_key=clean_owner)

        # Group candidate turns by conversation_id preserving chronological turn_index order.
        by_conv: dict[str, list[dict[str, Any]]] = {}
        for row in candidates:
            cid = str(row.get("conversation_id") or "").strip()
            if cid:
                by_conv.setdefault(cid, []).append(dict(row))

        valid_objs = self._safe_load_ids(self._valid_obj_loader, clean_team, clean_owner)
        valid_kbs = self._safe_load_ids(self._valid_kb_loader, clean_team, clean_owner)
        valid_scheds = self._safe_load_ids(self._valid_sched_loader, clean_team, clean_owner)

        convs_processed = 0
        turns_processed = 0
        turns_skipped_ephemeral = 0
        turns_skipped_ineligible = 0
        episodes_committed = 0
        topics_created = 0
        topics_updated = 0
        topics_resynthesized = 0
        topics_merged = 0
        cues_recorded = 0
        decisions_recorded = 0
        commit_conflicts = 0
        used_own_model = False
        skipped_team_for_own = False
        breadcrumbs: list[dict[str, Any]] = []

        for cid in sorted(by_conv):
            if time.monotonic() >= deadline:
                truncated = True
                break
            thread = self._conv_store.get_thread(cid)
            if not thread:
                turns_skipped_ineligible += len(by_conv[cid])
                continue
            if str(thread.get("team_id") or "").strip() != clean_team:
                turns_skipped_ineligible += len(by_conv[cid])
                continue
            if str(thread.get("owner_canonical_user_id") or "").strip() != clean_owner:
                turns_skipped_ineligible += len(by_conv[cid])
                continue

            earliest_tainted: Optional[int] = None
            get_earliest = getattr(self._conv_store, "get_earliest_tainted_turn_index", None)
            if callable(get_earliest):
                earliest_tainted = get_earliest(cid)

            latest_epoch: Optional[Mapping[str, Any]] = None
            get_epoch = getattr(self._conv_store, "get_latest_context_epoch", None)
            if callable(get_epoch):
                latest_epoch = get_epoch(cid)
            checkpoint = (
                coerce_topic_checkpoint(latest_epoch.get("topic_states"))
                if isinstance(latest_epoch, Mapping) and latest_epoch.get("topic_states")
                else None
            )

            thread_tags: list[str] = []
            get_thread_tags = getattr(self._conv_store, "list_thread_tags", None)
            if callable(get_thread_tags):
                for item in get_thread_tags(cid) or ():
                    val = (
                        str(item.get("tag") or item.get("tag_name") or item.get("slug") or "").strip()
                        if isinstance(item, Mapping)
                        else str(item or "").strip()
                    )
                    if val:
                        thread_tags.append(val)

            turn_tags_map: dict[int, list[str]] = {}
            get_turn_tags = getattr(self._conv_store, "list_turn_tags", None)
            if callable(get_turn_tags):
                for turn in by_conv[cid]:
                    t_idx = int(turn.get("turn_index") or 0)
                    if t_idx <= 0:
                        continue
                    extracted_tt: list[str] = []
                    for item in get_turn_tags(conversation_id=cid, turn_index=t_idx) or ():
                        val = (
                            str(item.get("tag") or item.get("tag_name") or item.get("slug") or "").strip()
                            if isinstance(item, Mapping)
                            else str(item or "").strip()
                        )
                        if val:
                            extracted_tt.append(val)
                    if extracted_tt:
                        turn_tags_map[t_idx] = extracted_tt

            # Filter eligible substantive turns in this conversation.
            conv_turns = sorted(by_conv[cid], key=lambda t: int(t.get("turn_index") or 0))
            substantive_turns: list[dict[str, Any]] = []
            authoritative_turn_indices: set[int] = set()
            authoritative_artifacts: set[str] = set()
            for turn in conv_turns:
                t_idx = int(turn.get("turn_index") or 0)
                if not is_eligible_dream_turn(turn, thread=thread):
                    turns_skipped_ineligible += 1
                    continue
                authoritative_turn_indices.add(t_idx)
                for art in turn.get("tool_artifact_manifest") or turn.get("artifact_summary") or ():
                    if isinstance(art, Mapping):
                        p = str(art.get("storage_path") or art.get("path") or "").strip()
                        if p:
                            authoritative_artifacts.add(p)
                if is_ephemeral_chatter_turn(turn, turn_tags=turn_tags_map.get(t_idx, ())):
                    turns_skipped_ephemeral += 1
                    continue
                substantive_turns.append(turn)

            if not substantive_turns:
                continue
            convs_processed += 1

            # Stage 2: Group interleaved substantive turns into non-contiguous topic segments.
            seg_turns_by_key: dict[str, list[dict[str, Any]]] = {}
            seg_title_by_key: dict[str, str] = {}
            seg_tokens_by_key: dict[str, set[str]] = {}
            seg_tags_by_key: dict[str, list[str]] = {}

            for turn in substantive_turns:
                t_idx = int(turn.get("turn_index") or 0)
                user_text = _clean_user_text(turn)
                t_tags = turn_tags_map.get(t_idx, [])
                skey, stitle = _resolve_turn_segment_key(
                    turn=turn,
                    user_text=user_text,
                    turn_tags=t_tags,
                    checkpoint=checkpoint,
                    open_segments=seg_tokens_by_key,
                    ranker=self._ranker,
                    team_id=clean_team,
                    owner_scope_key=clean_owner,
                    thread=thread,
                    thread_tags=thread_tags,
                )
                seg_turns_by_key.setdefault(skey, []).append(turn)
                seg_title_by_key.setdefault(skey, stitle)
                seg_tokens_by_key.setdefault(skey, set()).update(tokenize_dream_text(f"{stitle} {user_text}"))
                for tag in t_tags:
                    clean_t = str(tag).strip()
                    if clean_t and clean_t.casefold() not in _GENERIC_TAGS:
                        seg_tags_by_key.setdefault(skey, [])
                        if clean_t not in seg_tags_by_key[skey]:
                            seg_tags_by_key[skey].append(clean_t)

            # Process each topic segment through Stages 2 (decisions/Gate-1), 3 (synthesis/cues), and 4 (atomic commit).
            for skey in sorted(seg_turns_by_key):
                if time.monotonic() >= deadline:
                    truncated = True
                    break
                sturns = seg_turns_by_key[skey]
                stitle = seg_title_by_key[skey]
                stags = tuple(seg_tags_by_key.get(skey, ()))
                turn_indices = tuple(sorted(int(t["turn_index"]) for t in sturns))

                # Determine monotonic taint across all turns in this segment.
                seg_tainted = False
                seg_taint_sources: list[str] = []
                for turn in sturns:
                    t_tainted, t_sources = _is_turn_tainted(turn, earliest_tainted_turn=earliest_tainted)
                    if t_tainted:
                        seg_tainted = True
                        for src in t_sources:
                            if src not in seg_taint_sources:
                                seg_taint_sources.append(src)

                # Resolve existing topic BEFORE extracting decisions so retractions match stored active decisions!
                pre_segment = ExtractedDreamSegment(
                    topic_key=skey,
                    title=stitle,
                    turn_indices=turn_indices,
                    episode_summary=" ".join(_clean_user_text(t)[:120] for t in sturns[:3]),
                    tags=stags,
                )
                observed_ver_rec = self._repo.get_index_version(
                    team_id=clean_team,
                    owner_scope_key=clean_owner,
                )
                observed_token = observed_ver_rec.token if observed_ver_rec is not None else ("", 0)
                existing_topic = self._resolve_target_topic(
                    team_id=clean_team,
                    owner_scope_key=clean_owner,
                    segment=pre_segment,
                )

                active_by_key: dict[str, str] = {}
                if existing_topic is not None:
                    prior_decs: Sequence[DreamDecisionRecord] = self._repo.list_decisions(
                        team_id=clean_team,
                        owner_scope_key=clean_owner,
                        topic_id=existing_topic.topic_id,
                        statuses=("active",),
                        statement_kinds=("assert",),
                    )
                    for pdec in prior_decs:
                        active_by_key[pdec.decision_key] = pdec.decision_text

                # Extract decisions, open loops, and Gate-1 verified citations.
                extracted_decisions: list[ExtractedDecision] = []
                extracted_loops: list[str] = []
                for turn in sturns:
                    t_idx = int(turn["turn_index"])
                    user_text = _clean_user_text(turn)
                    vf = str(turn.get("created_at") or "").strip() or None
                    extracted_decisions.extend(
                        _extract_turn_decisions(
                            conversation_id=cid,
                            turn_index=t_idx,
                            user_text=user_text,
                            valid_from_utc=vf,
                            active_by_key=active_by_key,
                        )
                    )
                    for loop in _extract_open_loops(user_text):
                        if loop not in extracted_loops:
                            extracted_loops.append(loop)

                # Also import compacted checkpoint decisions whose turn_index is in this segment (if any).
                if checkpoint is not None:
                    for ck_key, ck_state in checkpoint.topics.items():
                        if normalize_dream_slug(ck_key) != skey:
                            continue
                        for ck_dec in ck_state.decisions:
                            if int(ck_dec.turn_index) not in turn_indices:
                                continue
                            ck_dkey = normalize_dream_slug(ck_dec.key, fallback="decision")
                            ck_dtext = f"{ck_dec.key}: {ck_dec.value}".strip(": ")
                            if not any(
                                d.source_turn_index == int(ck_dec.turn_index) and d.decision_key == ck_dkey
                                for d in extracted_decisions
                            ):
                                extracted_decisions.append(
                                    ExtractedDecision(
                                        decision_key=ck_dkey,
                                        decision_text=ck_dtext,
                                        action="active",
                                        source_conversation_id=cid,
                                        source_turn_index=int(ck_dec.turn_index),
                                    )
                                )

                raw_cites = _extract_raw_citations(cid, sturns)
                verified_cites = verify_segment_citations_gate1(
                    raw_cites,
                    conversation_id=cid,
                    authoritative_turn_indices=authoritative_turn_indices,
                    authoritative_artifact_paths=authoritative_artifacts,
                    valid_objective_ids=valid_objs,
                    valid_kb_refs=valid_kbs,
                    valid_schedule_ids=valid_scheds,
                )
                ep_summary = _build_deterministic_episode_summary(
                    title=stitle,
                    turns=sturns,
                    tainted=seg_tainted,
                    decisions=extracted_decisions,
                )

                # Stage 3: Flag-gated non-rolling summary rebuild (flags OR every K=5 touches).
                rebuilt_summary_text: Optional[str] = None
                did_resynthesize = False
                existing_loops = set(existing_topic.open_loops) if existing_topic is not None else set()
                open_loops_changed = bool(set(extracted_loops) - existing_loops)
                needs_rebuild = (
                    existing_topic is None
                    or existing_topic.needs_resynthesis
                    or not existing_topic.summary_text.strip()
                    or bool(extracted_decisions)
                    or open_loops_changed
                    or (existing_topic.touches_since_synthesis + 1) >= self._resynth_k
                )
                if needs_rebuild:
                    prior_ep_summaries: list[str] = []
                    if existing_topic is not None:
                        prior_eps = self._repo.list_episodes(
                            team_id=clean_team,
                            owner_scope_key=clean_owner,
                            topic_id=existing_topic.topic_id,
                            limit=200,
                        )
                        prior_ep_summaries = [ep.episode_summary for ep in prior_eps if ep.episode_summary.strip()]
                    all_ep_summaries = [*prior_ep_summaries, ep_summary]
                    active_dec_texts = list(active_by_key.values())
                    rebuilt_summary_text, u_own, s_team = self._synthesize_nonrolling_summary(
                        team_id=clean_team,
                        owner_scope_key=clean_owner,
                        title=existing_topic.title if existing_topic is not None else stitle,
                        episode_summaries=all_ep_summaries,
                        active_decisions=active_dec_texts,
                        allow_llm_synthesis=allow_llm_synthesis,
                    )
                    used_own_model = used_own_model or u_own
                    skipped_team_for_own = skipped_team_for_own or s_team
                    did_resynthesize = existing_topic is not None

                # Optional card embedding (also re-embeds topics whose embedding was cleared by cleanup/merge).
                card_emb: Any = ...
                card_scale: Any = ...
                card_dim: Any = ...
                needs_embed = (
                    self._embedder is not None
                    and (
                        existing_topic is None
                        or did_resynthesize
                        or existing_topic.card_embedding is None
                    )
                )
                if needs_embed:
                    card_emb, card_scale, card_dim = self._maybe_embed_card(
                        title=existing_topic.title if existing_topic is not None else stitle,
                        summary_text=(
                            rebuilt_summary_text
                            if rebuilt_summary_text is not None
                            else (existing_topic.summary_text if existing_topic is not None else ep_summary)
                        ),
                        tags=tuple(sorted(set(stags) | set(existing_topic.tags if existing_topic else ()))),
                        active_decisions=list(active_by_key.values()),
                    )

                # Closed-loop word-only cue harvesting (strictly untainted user-authored text only).
                cues_to_commit: list[DreamCueInput] = []
                if not seg_tainted:
                    owner_df = self._ranker.get_owner_term_doc_freq(
                        team_id=clean_team,
                        owner_scope_key=clean_owner,
                    )
                    existing_tokens = (
                        existing_topic.pretokenized_text.split()
                        if existing_topic is not None and existing_topic.pretokenized_text
                        else tokenize_dream_text(f"{stitle} {' '.join(stags)}")
                    )
                    cue_origin = "confirmed" if existing_topic is not None else "dream"
                    for turn in sturns:
                        t_idx = int(turn["turn_index"])
                        harvested = harvest_word_cues(
                            _clean_user_text(turn),
                            source_conversation_id=cid,
                            source_turn_index=t_idx,
                            origin=cue_origin,
                            external_content_tainted=False,
                            existing_topic_tokens=existing_tokens,
                            owner_term_doc_freq=owner_df,
                            max_cues=6,
                        )
                        cues_to_commit.extend(harvested)

                # Convert decisions into repository mutations.
                dec_mutations = [
                    DreamDecisionMutation(
                        decision_key=d.decision_key,
                        decision_text=d.decision_text,
                        action=d.action,
                        retraction_reason=d.retraction_reason,
                        target_decision_text=d.target_decision_text,
                        source_conversation_id=d.source_conversation_id,
                        source_turn_index=d.source_turn_index,
                        external_content_tainted=seg_tainted,
                        taint_sources=tuple(seg_taint_sources) if seg_tainted else (),
                        valid_from_utc=d.valid_from_utc,
                    )
                    for d in extracted_decisions
                ]

                linked_records: dict[str, list[str]] = {"conversation_ids": [cid]}
                if verified_cites.artifact_paths:
                    linked_records["artifact_ids"] = list(verified_cites.artifact_paths)
                if verified_cites.objective_ids:
                    linked_records["objective_ids"] = list(verified_cites.objective_ids)
                if verified_cites.kb_page_refs:
                    linked_records["kb_page_ids"] = list(verified_cites.kb_page_refs)
                if verified_cites.schedule_ids:
                    linked_records["schedule_ids"] = list(verified_cites.schedule_ids)

                # Stage 4: Single-transaction atomic turn-guarded commit.
                needs_ver_guard = (rebuilt_summary_text is not None) or (card_emb is not ...)
                commit_res = self._repo.commit_episode_with_turn_guards(
                    team_id=clean_team,
                    owner_scope_key=clean_owner,
                    conversation_id=cid,
                    turn_indices=turn_indices,
                    topic_id=existing_topic.topic_id if existing_topic is not None else None,
                    create_title=stitle if existing_topic is None else None,
                    create_slug=skey if existing_topic is None else None,
                    episode_title=stitle,
                    episode_summary=ep_summary,
                    open_loops=extracted_loops,
                    tags=stags,
                    citations={
                        "conversation_ids": list(verified_cites.conversation_ids),
                        "turn_indices": list(verified_cites.turn_indices),
                        "artifact_paths": list(verified_cites.artifact_paths),
                        "objective_ids": list(verified_cites.objective_ids),
                        "kb_page_refs": list(verified_cites.kb_page_refs),
                        "schedule_ids": list(verified_cites.schedule_ids),
                    },
                    linked_records=linked_records,
                    external_content_tainted=seg_tainted,
                    taint_sources=tuple(seg_taint_sources),
                    decisions=dec_mutations,
                    cues=cues_to_commit,
                    rebuilt_summary_text=rebuilt_summary_text,
                    card_embedding=card_emb,
                    card_embedding_scale=card_scale,
                    card_embedding_dim=card_dim,
                    expected_index_version=observed_token if needs_ver_guard else None,
                    now_utc=ts,
                )
                if not commit_res.committed:
                    commit_conflicts += 1
                    self._logger.info(
                        "event=dream_consolidation_commit_skipped conversation_id=%s reason=%s",
                        cid,
                        commit_res.reason,
                    )
                    continue

                turns_processed += len(turn_indices)
                episodes_committed += 1
                if existing_topic is None:
                    topics_created += 1
                else:
                    topics_updated += 1
                if did_resynthesize:
                    topics_resynthesized += 1
                cues_recorded += commit_res.cue_count
                decisions_recorded += len(commit_res.decision_ids)
                breadcrumbs.append(
                    {
                        "topic_id": commit_res.topic_id,
                        "episode_id": commit_res.episode_id,
                        "turn_indices": list(turn_indices),
                    }
                )

        # Update ACT-R activation decay after committing episodes (only if still within budget).
        if episodes_committed > 0 and time.monotonic() < deadline:
            self.apply_actr_decay(team_id=clean_team, owner_scope_key=clean_owner, now_utc=ts)

        return DreamConsolidationPassResult(
            owner_scope_key=clean_owner,
            conversations_processed=convs_processed,
            turns_processed=turns_processed,
            turns_skipped_ephemeral=turns_skipped_ephemeral,
            turns_skipped_ineligible=turns_skipped_ineligible,
            episodes_committed=episodes_committed,
            topics_created=topics_created,
            topics_updated=topics_updated,
            topics_resynthesized=topics_resynthesized,
            topics_merged=topics_merged,
            cues_recorded=cues_recorded,
            decisions_recorded=decisions_recorded,
            commit_conflicts=commit_conflicts,
            breadcrumbs=tuple(breadcrumbs),
            truncated_by_budget=truncated,
            used_own_model=used_own_model,
            skipped_team_model_for_own_model_user=skipped_team_for_own,
        )


# -- Deduplicated Entry Points (Post-Compaction & MemReview Sweep) ----------------------


def make_post_compaction_dream_hook(
    dream_repository: Optional[DreamTopicRepository],
    ranker: Optional[DreamRecallRanker],
    *,
    max_turns_per_pass: int = DEFAULT_MAX_TURNS_PER_PASS,
    max_seconds_per_pass: float = DEFAULT_MAX_SECONDS_PER_PASS,
    logger_: Optional[logging.Logger] = None,
) -> Optional[Callable[[ConversationStore, Mapping[str, Any], Sequence[Mapping[str, Any]], Mapping[str, Any]], Any]]:
    """Build a bounded, strictly deterministic post-compaction Dream consolidation callback."""

    if dream_repository is None or ranker is None:
        return None
    log = logger_ or logger

    def _hook(
        store: ConversationStore,
        thread: Mapping[str, Any],
        turns_to_compact: Sequence[Mapping[str, Any]],
        epoch: Mapping[str, Any],
    ) -> Optional[DreamConsolidationPassResult]:
        del turns_to_compact, epoch
        team_id = str(thread.get("team_id") or "").strip()
        owner = str(thread.get("owner_canonical_user_id") or "").strip()
        conv_id = str(thread.get("conversation_id") or "").strip()
        if not (team_id and owner and conv_id) or is_worker_conversation_id(conv_id):
            return None
        runtime = DreamConsolidationRuntime(
            dream_repository=dream_repository,
            ranker=ranker,
            conversation_store=store,
            max_turns_per_pass=max_turns_per_pass,
            max_seconds_per_pass=max_seconds_per_pass,
            logger_=log,
        )
        return runtime.consolidate_conversation(
            team_id=team_id,
            owner_scope_key=owner,
            conversation_id=conv_id,
            allow_llm_synthesis=False,
        )

    return _hook


def run_memory_review_dream_sweep(
    agent: Any,
    *,
    owner_canonical_user_id: str,
    max_turns_per_pass: int = DEFAULT_MAX_TURNS_PER_PASS,
    max_seconds_per_pass: float = DEFAULT_MAX_SECONDS_PER_PASS,
) -> Optional[DreamConsolidationPassResult]:
    """Run a bounded, strictly deterministic Dream sweep during MemReview schedule preparation.

    Deduplicates automatically with post-compaction triggers via ``dream_consolidated_at_utc``.
    """

    stores = getattr(agent, "stores", None)
    dream_repo = getattr(stores, "dream_topic_repository", None)
    ranker = getattr(stores, "dream_recall_ranker", None)
    conv_store = getattr(stores, "conversation_store", None)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    owner = str(owner_canonical_user_id or "").strip()
    if dream_repo is None or ranker is None or conv_store is None or not (team_id and owner):
        return None
    runtime = DreamConsolidationRuntime(
        dream_repository=dream_repo,
        ranker=ranker,
        conversation_store=conv_store,
        max_turns_per_pass=max_turns_per_pass,
        max_seconds_per_pass=max_seconds_per_pass,
        logger_=getattr(agent, "logger", logger),
    )
    return runtime.consolidate_owner(
        team_id=team_id,
        owner_scope_key=owner,
        allow_llm_synthesis=False,
    )


def make_agent_own_model_checker(agent: Any) -> OwnModelChecker:
    """Return an ``OwnModelChecker`` backed by ``custom_agents.person_model_runtime.own_model``."""

    from custom_agents.person_model_runtime import own_model as resolve_own_model

    def _check(team_id: str, owner_scope_key: str) -> Any:
        del team_id
        return resolve_own_model(agent, owner_scope_key)

    return _check


__all__ = [
    "ACTR_DECAY_EXPONENT",
    "ACTIVE_REVIVAL_THRESHOLD",
    "ATTACH_BM25_THRESHOLD",
    "DEFAULT_MAX_SECONDS_PER_PASS",
    "DEFAULT_MAX_TURNS_PER_PASS",
    "DORMANT_ACTIVATION_THRESHOLD",
    "DreamConsolidationPassResult",
    "DreamConsolidationRuntime",
    "ExtractedCitations",
    "ExtractedDecision",
    "ExtractedDreamSegment",
    "RESYNTHESIS_TOUCH_THRESHOLD",
    "can_promote_dream_to_pinned_memory",
    "compute_actr_activation",
    "is_eligible_dream_turn",
    "is_ephemeral_chatter_turn",
    "make_agent_own_model_checker",
    "make_post_compaction_dream_hook",
    "run_memory_review_dream_sweep",
    "verify_segment_citations_gate1",
]
