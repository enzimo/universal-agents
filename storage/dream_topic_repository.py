"""Dual-backend (SQLite 3 + PostgreSQL 17) repository for the bi-temporal Dream topic graph.

Stores personal longitudinal topic threads, non-contiguous conversation episodes,
event-sourced bi-temporal decision statements (``assert`` / ``retract`` replayed into
``active`` / ``superseded`` / ``retracted``), topic edges, episode-anchored tag aliases,
episode-anchored word-only cues, a generation-guarded 1-row ``dream_index_version``
counter per owner, and departure hold rows.

Invariants:
- Scope isolation: schema includes ``scope_kind`` and ``owner_scope_key`` from day one
  for future team-topic support, while all runtime reads and writes in this release
  enforce ``scope_kind == 'personal'`` and a non-empty ``owner_scope_key`` fail-closed.
- Canonical acyclic PostgreSQL lock order:
  ``PINNED_MEMORY_WRITE_LOCK_KEY -> KNOWLEDGE_WRITE_LOCK_KEY -> conversation_threads
  (all needed rows in one ordered ASC pass) -> DREAM_TOPIC_WRITE_LOCK_KEY ->
  ARTIFACT_REPOSITORY_WRITE_LOCK_KEY -> team_coordination``.
- Single-writer ownership: every SQL statement uses explicit static table names
  owned by this module, and cross-table conversation turn guards/unmarks delegate to
  ``storage.conversation_repository`` in-tx helpers.
- Commutative bi-temporal decision replay: every assertion, restatement, supersession,
  and retraction is stored as its own immutable statement row with ``statement_kind``
  (``assert`` or ``retract``), ``source_conversation_id``, ``source_turn_index``,
  ``statement_order``, ``episode_id``, ``valid_from_utc``, and its own taint. Derived
  ``status``, ``superseded_by_decision_id``, and ``valid_until_utc`` are computed purely
  by sorting surviving rows on ``(valid_from_utc, source_turn_index, statement_order,
  source_conversation_id, decision_id)`` (independent of consolidation arrival order).
  History clean-up deletes rows sourced from cleaned turns/episodes via the source
  index and replays the remaining rows, producing the exact same state as a fresh build.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import logging
from typing import Any, Literal, Optional
import unicodedata

from id_generation import new_id
from ua_kernel.memory_sensitivity import (
    ORDINARY,
    SENSITIVE,
    SET_BY_AGENT,
    SET_BY_PERSON,
    UNREVIEWED,
    PersonChoseMarkError,
    SensitivityMark,
    checked_mark,
    checked_setter,
    mark_refusal,
    merged_mark,
    next_mark,
    only_the_person_may,
    shown_as_sensitive,
    stored_mark,
)
from storage.config import StorageSettings
from storage.conversation_repository import (
    clear_dream_consolidation_marks_for_turns_in_tx,
    clear_stored_layer2_snapshots_in_tx,
    ensure_dream_turn_columns_in_tx,
    lock_conversation_threads_for_snapshot_clear_in_tx,
    resolve_verified_turn_timestamps_in_tx,
    verify_and_mark_turns_dream_consolidated_in_tx,
    verify_turns_exist_for_owner_in_tx,
)
from storage.postgres_connection import DREAM_TOPIC_WRITE_LOCK_KEY
from storage.repository_base import DualBackendStore
from storage.row_codecs import utc_now_iso
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SqlDialect, pg_advisory_xact_lock, table_exists
from storage.table_columns import ensure_column

logger = logging.getLogger(__name__)

SCOPE_KIND_PERSONAL = "personal"
VALID_TOPIC_STATUSES = frozenset({"active", "dormant", "merged", "deleted"})
VALID_DECISION_STATUSES = frozenset({"active", "superseded", "retracted"})
VALID_STATEMENT_KINDS = frozenset({"assert", "retract"})
PENDING_ASSERT_DECISION_KEY = "__pending_assert__"
PENDING_RETRACT_DECISION_KEY = "__pending_retract__"
PENDING_DECISION_KEYS = frozenset({PENDING_ASSERT_DECISION_KEY, PENDING_RETRACT_DECISION_KEY})
VALID_CUE_ORIGINS = frozenset({"dream", "confirmed"})
VALID_EDGE_RELATIONS = frozenset({"related", "depends_on", "split_from", "merged_into", "follows"})

MAX_REDIRECT_HOPS = 16
_BYTES_KEY = "$bytes"

_DREAM_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "which",
        "while",
        "into",
        "onto",
        "over",
        "under",
        "about",
        "after",
        "before",
        "between",
        "there",
        "their",
        "these",
        "those",
        "would",
        "could",
        "should",
        "have",
        "has",
        "had",
        "been",
        "being",
        "were",
        "was",
        "are",
        "will",
        "shall",
        "just",
        "also",
        "only",
        "some",
        "more",
        "most",
        "such",
        "than",
        "then",
        "them",
        "they",
        "your",
        "ours",
        "very",
        "here",
        "still",
    }
)


class DreamScopeError(ValueError):
    """Raised when a Dream topic operation violates personal-scope or owner invariants."""


class DreamRedirectCycleError(ValueError):
    """Raised when a topic merge would create a redirect cycle or exceed redirect hops."""


class DreamTopicStateChangedError(RuntimeError):
    """Raised when an optimistic-concurrency write sees a newer ``(generation_id, version)``."""


@dataclass(frozen=True)
class DreamIndexVersion:
    """Generation-guarded monotonic index version for one owner's Dream graph."""

    team_id: str
    scope_kind: str
    owner_scope_key: str
    generation_id: str
    version: int
    updated_at_utc: str

    @property
    def token(self) -> tuple[str, int]:
        return (self.generation_id, self.version)


@dataclass(frozen=True)
class DreamTopicRecord:
    topic_id: str
    team_id: str
    scope_kind: str
    owner_scope_key: str
    slug: str
    title: str
    status: str
    summary_text: str
    open_loops: tuple[str, ...]
    tags: tuple[str, ...]
    linked_records: dict[str, list[str]]
    external_content_tainted: bool
    taint_sources: tuple[str, ...]
    merged_into_topic_id: Optional[str]
    activation_score: float
    touch_count: int
    touches_since_synthesis: int
    needs_resynthesis: bool
    summary_rebuilt_at_utc: Optional[str]
    first_seen_at_utc: str
    last_active_at_utc: str
    epoch_inserted_seq: int
    pretokenized_text: str
    card_embedding: Optional[bytes]
    card_embedding_scale: Optional[float]
    card_embedding_dim: Optional[int]
    created_at_utc: str
    updated_at_utc: str
    # Whether others in a group chat may hear about the topic, who said so, and when the
    # person was told an agent marked it (ua_kernel.memory_sensitivity). Empty until reviewed.
    sensitivity: Optional[str] = None
    sensitivity_set_by: Optional[str] = None
    sensitivity_told_at_utc: Optional[str] = None

    @property
    def sensitivity_mark(self) -> SensitivityMark:
        return SensitivityMark(self.sensitivity, self.sensitivity_set_by)


@dataclass(frozen=True)
class DreamEpisodeRecord:
    episode_id: str
    topic_id: str
    team_id: str
    scope_kind: str
    owner_scope_key: str
    conversation_id: str
    turn_indices: tuple[int, ...]
    episode_title: str
    episode_summary: str
    open_loops: tuple[str, ...]
    tags: tuple[str, ...]
    citations: dict[str, Any]
    external_content_tainted: bool
    taint_sources: tuple[str, ...]
    started_at_utc: str
    ended_at_utc: str
    created_at_utc: str
    updated_at_utc: str
    topic_title: Optional[str] = None
    topic_slug: Optional[str] = None


@dataclass(frozen=True)
class DreamDecisionRecord:
    decision_id: str
    topic_id: str
    episode_id: Optional[str]
    team_id: str
    scope_kind: str
    owner_scope_key: str
    source_conversation_id: str
    source_turn_index: int
    statement_kind: str  # assert | retract
    statement_order: int
    decision_key: str
    decision_text: str
    status: str  # active | superseded | retracted
    superseded_by_decision_id: Optional[str]
    retracted_by_decision_id: Optional[str]
    target_decision_text: Optional[str]
    retraction_reason: Optional[str]
    external_content_tainted: bool
    taint_sources: tuple[str, ...]
    valid_from_utc: str
    valid_until_utc: Optional[str]
    recorded_at_utc: str
    updated_at_utc: str
    target_decision_sha256: Optional[str] = None
    deferred_target_fragment: Optional[str] = None
    own_decision_key: Optional[str] = None
    allow_cross_topic_rebind: bool = False


@dataclass(frozen=True)
class DreamCueRecord:
    cue_id: str
    topic_id: str
    episode_id: str
    team_id: str
    scope_kind: str
    owner_scope_key: str
    source_conversation_id: str
    source_turn_index: int
    cue_word: str
    origin: str
    weight: float
    created_at_utc: str


@dataclass(frozen=True)
class DreamEdgeRecord:
    edge_id: str
    team_id: str
    scope_kind: str
    owner_scope_key: str
    src_topic_id: str
    dst_topic_id: str
    relation: str
    weight: float
    created_at_utc: str
    updated_at_utc: str


@dataclass(frozen=True)
class DreamTagAliasRecord:
    team_id: str
    scope_kind: str
    owner_scope_key: str
    alias_tag: str
    canonical_tag: str
    topic_id: Optional[str]
    episode_id: str
    created_at_utc: str
    updated_at_utc: str


@dataclass(frozen=True)
class DreamOwnerRankerSnapshot:
    """Consistent single-read snapshot of one owner's topics, decisions, cues, and aliases."""

    index_version: Optional[DreamIndexVersion]
    topics: tuple[DreamTopicRecord, ...]
    decisions_by_topic: dict[str, tuple[DreamDecisionRecord, ...]]
    cues_by_topic: dict[str, tuple[DreamCueRecord, ...]]
    aliases_by_topic: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class DreamDecisionMutation:
    """Decision statement passed to atomic episode commit or record_decision.

    When ``action == 'retract'``, ``target_decision_text`` (if supplied) must match
    the normalized stored ``decision_text`` of the decision being retracted.
    """

    decision_key: str
    decision_text: str
    action: str = "active"  # active | supersede | retract
    retraction_reason: Optional[str] = None
    target_decision_text: Optional[str] = None
    source_conversation_id: str = ""
    source_turn_index: int = 0
    statement_order: Optional[int] = None
    external_content_tainted: bool = False
    taint_sources: tuple[str, ...] = ()
    valid_from_utc: Optional[str] = None
    target_decision_sha256: Optional[str] = None
    deferred_target_fragment: Optional[str] = None
    own_decision_key: Optional[str] = None
    allow_cross_topic_rebind: bool = False


@dataclass(frozen=True)
class DreamCueInput:
    """Word-only cue specification anchored to an untainted source turn."""

    cue_word: str
    origin: str = "dream"
    weight: float = 1.0
    source_conversation_id: str = ""
    source_turn_index: int = 0


@dataclass(frozen=True)
class DreamEpisodeCommitResult:
    """Result of an atomic single-transaction turn-guarded episode commit."""

    committed: bool
    reason: str
    topic_id: Optional[str] = None
    episode_id: Optional[str] = None
    decision_ids: tuple[str, ...] = ()
    unmatched_retraction_ids: tuple[str, ...] = ()
    cue_count: int = 0
    merged_count: int = 0
    layer2_invalidated: bool = False
    index_version: Optional[DreamIndexVersion] = None


@dataclass(frozen=True)
class DreamCleanupStats:
    """Counts recorded by in-tx history cleanup cascade."""

    deleted_episodes: int = 0
    deleted_topics: int = 0
    rebuilt_topics: int = 0
    deleted_decisions: int = 0
    deleted_cues: int = 0
    deleted_aliases: int = 0
    deleted_edges: int = 0
    unmarked_turns: int = 0
    snapshots_cleared: int = 0
    touched_topic_ids: tuple[str, ...] = field(default_factory=tuple)


def is_dream_combining_mark(ch: str) -> bool:
    """Return True for non-spacing/spacing combining marks (``Mn``/``Mc``), excluding variation selectors and ``Me``."""

    code = ord(ch)
    if (0xFE00 <= code <= 0xFE0F) or (0xE0100 <= code <= 0xE01EF):
        return False
    return unicodedata.category(ch) in ("Mn", "Mc")


def is_dream_word_char(ch: str, *, has_word_prefix: bool = True) -> bool:
    """Return True for Unicode letters/digits, or valid combining marks attached to an active word.

    Preserves vowel signs and tone marks in Devanagari, Bengali, Tamil, Thai, Arabic,
    and other scripts while excluding emoji variation selectors (``U+FE0F``) and
    enclosing marks (``Me``) so distinct emoji titles hash cleanly instead of colliding.
    """

    if ch.isalnum():
        return True
    return has_word_prefix and is_dream_combining_mark(ch)


def _is_nonspaced_script_char(ch: str) -> bool:
    """Return True for CJK / Hangul / Thai code points written without word spaces."""

    code = ord(ch)
    return (
        (0x3040 <= code <= 0x30FF)  # Hiragana / Katakana
        or (0x3400 <= code <= 0x4DBF)  # CJK Extension A
        or (0x4E00 <= code <= 0x9FFF)  # CJK Unified Ideographs
        or (0xAC00 <= code <= 0xD7AF)  # Hangul Syllables
        or (0x0E00 <= code <= 0x0E7F)  # Thai
    )


def normalize_dream_slug(value: str, *, fallback: str = "topic") -> str:
    """Normalize a Unicode topic slug or decision key without colliding non-Latin text into a generic fallback."""

    normalized = unicodedata.normalize("NFKC", str(value or "")).strip().casefold()
    if not normalized:
        return fallback
    parts: list[str] = []
    cur: list[str] = []
    for ch in normalized:
        if is_dream_word_char(ch, has_word_prefix=bool(cur)):
            cur.append(ch)
        else:
            if cur:
                parts.append("".join(cur))
                cur.clear()
    if cur:
        parts.append("".join(cur))
    slug = "-".join(parts)[:64].strip("-")
    if slug:
        return slug
    # Non-empty symbol/punctuation-only input gets a stable hash instead of a generic fallback collision.
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    prefix = str(fallback or "topic").strip() or "topic"
    return f"{prefix}-{digest}"[:64]


def tokenize_dream_text(text: str) -> list[str]:
    """Deterministic Unicode-aware lowercase lexical tokenizer shared by pretokenized index text and BM25.

    Supports Latin, Cyrillic, Greek, Arabic, Hebrew, Devanagari, Bengali, Tamil, and other
    space-delimited scripts (retaining combining vowel/diacritic marks), and emits overlapping
    grapheme pairs (bigrams) for non-spaced scripts such as Chinese, Japanese, Korean, and Thai.
    """

    raw = unicodedata.normalize("NFKC", str(text or "")).casefold()
    if not raw.strip():
        return []

    tokens: list[str] = []
    cur: list[str] = []

    def _flush() -> None:
        if not cur:
            return
        word = "".join(cur).strip("-_")
        cur.clear()
        if not word:
            return
        if any(_is_nonspaced_script_char(c) for c in word):
            sub: list[str] = []
            sub_is_cjk: Optional[bool] = None
            for ch in word:
                is_mark = is_dream_combining_mark(ch)
                is_cjk = sub_is_cjk if (is_mark and sub_is_cjk is not None) else _is_nonspaced_script_char(ch)
                if sub_is_cjk is None or is_cjk == sub_is_cjk:
                    sub.append(ch)
                    sub_is_cjk = is_cjk
                else:
                    _emit_run("".join(sub), bool(sub_is_cjk), tokens)
                    sub = [ch]
                    sub_is_cjk = is_cjk
            if sub:
                _emit_run("".join(sub), bool(sub_is_cjk), tokens)
        else:
            _emit_run(word, False, tokens)

    for ch in raw:
        if is_dream_word_char(ch, has_word_prefix=bool(cur)) or (ch in ("-", "_") and cur):
            cur.append(ch)
        else:
            _flush()
    _flush()
    return tokens


def _emit_run(run: str, is_nonspaced: bool, out: list[str]) -> None:
    clean = run.strip("-_")
    if not clean:
        return
    if is_nonspaced:
        # Group combining marks with their preceding base character so Thai/script vowel signs stay attached.
        units: list[str] = []
        for ch in clean:
            if is_dream_combining_mark(ch):
                if units:
                    units[-1] += ch
            elif ch.isalnum():
                units.append(ch)
        if len(units) == 1:
            out.append(units[0])
        elif len(units) >= 2:
            for idx in range(len(units) - 1):
                out.append(units[idx] + units[idx + 1])
        return
    if len(clean) < 2 or len(clean) > 32:
        return
    if clean in _DREAM_STOPWORDS:
        return
    out.append(clean)


def build_pretokenized_text(
    *,
    title: str,
    slug: str,
    tags: Sequence[str] = (),
    summary_text: str = "",
    active_decision_texts: Sequence[str] = (),
    alias_tags: Sequence[str] = (),
) -> str:
    """Build deterministic space-joined pre-tokenized lexical index text for fast cold loads."""

    parts = [
        str(title or ""),
        str(slug or "").replace("-", " ").replace("_", " "),
        " ".join(str(t or "") for t in tags),
        " ".join(str(a or "") for a in alias_tags),
        " ".join(str(d or "") for d in active_decision_texts),
        str(summary_text or ""),
    ]
    tokens = tokenize_dream_text(" ".join(parts))
    return " ".join(tokens)


def require_personal_scope(
    team_id: str, owner_scope_key: str, *, scope_kind: str = SCOPE_KIND_PERSONAL
) -> tuple[str, str, str]:
    """Validate strict personal scope fail-closed for all runtime reads and writes."""

    clean_team = str(team_id or "").strip()
    clean_scope = str(scope_kind or "").strip().lower()
    clean_owner = str(owner_scope_key or "").strip()
    if not clean_team:
        raise DreamScopeError("Dream topic operations require a non-empty team_id.")
    if clean_scope != SCOPE_KIND_PERSONAL:
        raise DreamScopeError(
            f"Unsupported dream scope_kind={scope_kind!r}; only 'personal' is active in this release."
        )
    if not clean_owner:
        raise DreamScopeError("Dream topic operations require a verified owner_scope_key.")
    return clean_team, clean_scope, clean_owner


def acquire_dream_topic_write_lock_in_tx(conn: Any, dialect: SqlDialect) -> None:
    """Acquire ``DREAM_TOPIC_WRITE_LOCK_KEY`` on PostgreSQL inside an open transaction."""

    if dialect is POSTGRES:
        pg_advisory_xact_lock(conn, dialect, DREAM_TOPIC_WRITE_LOCK_KEY)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _json_loads(raw: Any, default: Any) -> Any:
    if raw in (None, ""):
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return default


def _as_bytes(raw: Any) -> Optional[bytes]:
    if raw is None:
        return None
    if isinstance(raw, bytes):
        return raw
    if isinstance(raw, (bytearray, memoryview)):
        return bytes(raw)
    return None


def _encode_held_value(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {_BYTES_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    return value


def _decode_held_value(value: Any) -> Any:
    if isinstance(value, dict) and list(value.keys()) == [_BYTES_KEY]:
        return base64.b64decode(str(value[_BYTES_KEY]).encode("ascii"))
    return value


def _row_to_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    return {key: row[key] for key in row.keys()}


def _norm_decision_text(text: Any) -> str:
    """Canonicalize decision text for restatement and targeted-retraction comparison."""

    return " ".join(str(text or "").strip().casefold().split())


def _decision_text_sha256(text: Any) -> Optional[str]:
    """Return a stable SHA-256 digest of canonicalized decision text without storing the prose."""

    norm = _norm_decision_text(text)
    if not norm:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _deferred_decision_tokens(text: Any) -> set[str]:
    return {t for t in tokenize_dream_text(str(text or "")) if len(t) >= 2}


def _deferred_target_matches_assertion(fragment: str, decision_key: str, decision_text: str) -> bool:
    """Return True when a deferred cancellation/replacement fragment strictly targets ``(decision_key, decision_text)``."""

    frag_norm = _norm_decision_text(fragment)
    if not frag_norm:
        return False
    frag_slug = normalize_dream_slug(frag_norm, fallback="")
    if frag_slug and frag_slug == str(decision_key or "").strip():
        return True
    frag_tokens = _deferred_decision_tokens(frag_norm)
    if not frag_tokens:
        return False
    key_tokens = _deferred_decision_tokens(decision_key)
    val_tokens = _deferred_decision_tokens(decision_text) - key_tokens
    allowed = key_tokens | val_tokens
    if not allowed or not frag_tokens.issubset(allowed):
        return False
    if frag_tokens & val_tokens:
        return True
    return bool(frag_tokens & key_tokens) and frag_tokens.issubset(key_tokens)


def _clean_str_tuple(
    values: Sequence[Any],
    *,
    max_items: int = 64,
    keep_newest: bool = False,
) -> tuple[str, ...]:
    if keep_newest:
        rev_out: list[str] = []
        seen: set[str] = set()
        for item in reversed(list(values or ())):
            clean = str(item or "").strip()
            if clean and clean not in seen:
                seen.add(clean)
                rev_out.append(clean)
                if len(rev_out) >= max_items:
                    break
        rev_out.reverse()
        return tuple(rev_out)
    out: list[str] = []
    seen = set()
    for item in values or ():
        clean = str(item or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
            if len(out) >= max_items:
                break
    return tuple(out)


def _normalize_linked_records(raw: Any) -> dict[str, list[str]]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, list[str]] = {}
    for key in ("conversation_ids", "objective_ids", "kb_page_ids", "artifact_ids", "schedule_ids"):
        vals = _clean_str_tuple(raw.get(key) or (), max_items=64, keep_newest=True)
        if vals:
            out[key] = list(vals)
    return out


def _merge_linked_records(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for key in ("conversation_ids", "objective_ids", "kb_page_ids", "artifact_ids", "schedule_ids"):
        combined = _clean_str_tuple(
            [*(base.get(key) or ()), *(extra.get(key) or ())],
            max_items=64,
            keep_newest=True,
        )
        if combined:
            merged[key] = list(combined)
    return merged


def _row_to_topic(row: Any) -> DreamTopicRecord:
    mark, anomalous = stored_mark(row["sensitivity"], row["sensitivity_set_by"])
    if anomalous:
        logger.warning(
            "Normalized malformed stored Dream topic sensitivity mark fail-closed. "
            "event=dream_topic_malformed_sensitivity topic_id=%s",
            row["topic_id"],
        )
    return DreamTopicRecord(
        topic_id=str(row["topic_id"]),
        team_id=str(row["team_id"]),
        scope_kind=str(row["scope_kind"]),
        owner_scope_key=str(row["owner_scope_key"]),
        slug=str(row["slug"]),
        title=str(row["title"]),
        status=str(row["status"]),
        summary_text=str(row["summary_text"] or ""),
        open_loops=tuple(str(x) for x in (_json_loads(row["open_loops_json"], []) or [])),
        tags=tuple(str(x) for x in (_json_loads(row["tags_json"], []) or [])),
        linked_records=_normalize_linked_records(_json_loads(row["linked_records_json"], {})),
        external_content_tainted=bool(row["external_content_tainted"]),
        taint_sources=tuple(str(x) for x in (_json_loads(row["taint_sources_json"], []) or [])),
        merged_into_topic_id=str(row["merged_into_topic_id"]) if row["merged_into_topic_id"] else None,
        activation_score=float(row["activation_score"] if row["activation_score"] is not None else 1.0),
        touch_count=int(row["touch_count"] or 0),
        touches_since_synthesis=int(row["touches_since_synthesis"] or 0),
        needs_resynthesis=bool(row["needs_resynthesis"]),
        summary_rebuilt_at_utc=str(row["summary_rebuilt_at_utc"]) if row["summary_rebuilt_at_utc"] else None,
        first_seen_at_utc=str(row["first_seen_at_utc"]),
        last_active_at_utc=str(row["last_active_at_utc"]),
        epoch_inserted_seq=int(row["epoch_inserted_seq"] or 0),
        pretokenized_text=str(row["pretokenized_text"] or ""),
        card_embedding=_as_bytes(row["card_embedding"]),
        card_embedding_scale=(
            float(row["card_embedding_scale"]) if row["card_embedding_scale"] is not None else None
        ),
        card_embedding_dim=(
            int(row["card_embedding_dim"]) if row["card_embedding_dim"] is not None else None
        ),
        created_at_utc=str(row["created_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
        sensitivity=mark.value,
        sensitivity_set_by=mark.set_by,
        sensitivity_told_at_utc=row["sensitivity_told_at_utc"] or None,
    )


def _row_to_episode(row: Any) -> DreamEpisodeRecord:
    raw_turns = _json_loads(row["turn_indices_json"], [])
    turns = tuple(sorted({int(x) for x in raw_turns if isinstance(x, int) and x > 0}))
    cites_raw = _json_loads(row["citations_json"], {})
    return DreamEpisodeRecord(
        episode_id=str(row["episode_id"]),
        topic_id=str(row["topic_id"]),
        team_id=str(row["team_id"]),
        scope_kind=str(row["scope_kind"]),
        owner_scope_key=str(row["owner_scope_key"]),
        conversation_id=str(row["conversation_id"]),
        turn_indices=turns,
        episode_title=str(row["episode_title"] or ""),
        episode_summary=str(row["episode_summary"] or ""),
        open_loops=tuple(str(x) for x in (_json_loads(row["open_loops_json"], []) or [])),
        tags=tuple(str(x) for x in (_json_loads(row["tags_json"], []) or [])),
        citations=cites_raw if isinstance(cites_raw, dict) else {},
        external_content_tainted=bool(row["external_content_tainted"]),
        taint_sources=tuple(str(x) for x in (_json_loads(row["taint_sources_json"], []) or [])),
        started_at_utc=str(row["started_at_utc"]),
        ended_at_utc=str(row["ended_at_utc"]),
        created_at_utc=str(row["created_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
        topic_title=str(row["topic_title"]) if row["topic_title"] else None,
        topic_slug=str(row["topic_slug"]) if row["topic_slug"] else None,
    )


def _row_to_decision(row: Any) -> DreamDecisionRecord:
    return DreamDecisionRecord(
        decision_id=str(row["decision_id"]),
        topic_id=str(row["topic_id"]),
        episode_id=str(row["episode_id"]) if row["episode_id"] else None,
        team_id=str(row["team_id"]),
        scope_kind=str(row["scope_kind"]),
        owner_scope_key=str(row["owner_scope_key"]),
        source_conversation_id=str(row["source_conversation_id"] or ""),
        source_turn_index=int(row["source_turn_index"] or 0),
        statement_kind=str(row["statement_kind"] or "assert"),
        statement_order=int(row["statement_order"] or 0),
        decision_key=str(row["decision_key"]),
        decision_text=str(row["decision_text"]),
        status=str(row["status"]),
        superseded_by_decision_id=(
            str(row["superseded_by_decision_id"]) if row["superseded_by_decision_id"] else None
        ),
        retracted_by_decision_id=(
            str(row["retracted_by_decision_id"]) if row["retracted_by_decision_id"] else None
        ),
        target_decision_text=(
            str(row["target_decision_text"]) if row["target_decision_text"] else None
        ),
        retraction_reason=str(row["retraction_reason"]) if row["retraction_reason"] else None,
        external_content_tainted=bool(row["external_content_tainted"]),
        taint_sources=tuple(str(x) for x in (_json_loads(row["taint_sources_json"], []) or [])),
        valid_from_utc=str(row["valid_from_utc"]),
        valid_until_utc=str(row["valid_until_utc"]) if row["valid_until_utc"] else None,
        recorded_at_utc=str(row["recorded_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
        target_decision_sha256=(
            str(row["target_decision_sha256"])
            if "target_decision_sha256" in row.keys() and row["target_decision_sha256"]
            else None
        ),
        deferred_target_fragment=(
            str(row["deferred_target_fragment"])
            if "deferred_target_fragment" in row.keys() and row["deferred_target_fragment"]
            else None
        ),
        own_decision_key=(
            str(row["own_decision_key"])
            if "own_decision_key" in row.keys() and row["own_decision_key"]
            else None
        ),
    )


def _row_to_cue(row: Any) -> DreamCueRecord:
    return DreamCueRecord(
        cue_id=str(row["cue_id"]),
        topic_id=str(row["topic_id"]),
        episode_id=str(row["episode_id"]),
        team_id=str(row["team_id"]),
        scope_kind=str(row["scope_kind"]),
        owner_scope_key=str(row["owner_scope_key"]),
        source_conversation_id=str(row["source_conversation_id"] or ""),
        source_turn_index=int(row["source_turn_index"] or 0),
        cue_word=str(row["cue_word"]),
        origin=str(row["origin"]),
        weight=float(row["weight"] if row["weight"] is not None else 1.0),
        created_at_utc=str(row["created_at_utc"]),
    )


def _row_to_edge(row: Any) -> DreamEdgeRecord:
    return DreamEdgeRecord(
        edge_id=str(row["edge_id"]),
        team_id=str(row["team_id"]),
        scope_kind=str(row["scope_kind"]),
        owner_scope_key=str(row["owner_scope_key"]),
        src_topic_id=str(row["src_topic_id"]),
        dst_topic_id=str(row["dst_topic_id"]),
        relation=str(row["relation"]),
        weight=float(row["weight"] if row["weight"] is not None else 1.0),
        created_at_utc=str(row["created_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
    )


def _row_to_alias(row: Any) -> DreamTagAliasRecord:
    return DreamTagAliasRecord(
        team_id=str(row["team_id"]),
        scope_kind=str(row["scope_kind"]),
        owner_scope_key=str(row["owner_scope_key"]),
        alias_tag=str(row["alias_tag"]),
        canonical_tag=str(row["canonical_tag"]),
        topic_id=str(row["topic_id"]) if row["topic_id"] else None,
        episode_id=str(row["episode_id"] or ""),
        created_at_utc=str(row["created_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
    )


def _current_index_version_tuple_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
) -> tuple[str, int]:
    if not table_exists(conn, dialect, "dream_index_version"):
        return ("", 0)
    b = dialect.bind
    row = conn.execute(
        f"""
        SELECT generation_id, version
        FROM dream_index_version
        WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (team_id, scope_kind, owner_scope_key),
    ).fetchone()
    if row is None:
        return ("", 0)
    return (str(row["generation_id"]), int(row["version"] or 0))


def _bump_index_version_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
    now_ts: Optional[str] = None,
) -> DreamIndexVersion:
    """Increment the 1-row generation-guarded ``dream_index_version`` counter inside the caller's tx."""

    if not table_exists(conn, dialect, "dream_index_version"):
        ts = now_ts or utc_now_iso()
        return DreamIndexVersion(
            team_id=team_id,
            scope_kind=scope_kind,
            owner_scope_key=owner_scope_key,
            generation_id="",
            version=0,
            updated_at_utc=ts,
        )
    b = dialect.bind
    ts = now_ts or utc_now_iso()
    existing = conn.execute(
        f"""
        SELECT generation_id, version
        FROM dream_index_version
        WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (team_id, scope_kind, owner_scope_key),
    ).fetchone()
    if existing is None:
        gen_id = new_id("dream_gen")
        new_ver = 1
        conn.execute(
            f"""
            INSERT INTO dream_index_version (
                team_id, scope_kind, owner_scope_key, generation_id, version, updated_at_utc
            ) VALUES ({b}, {b}, {b}, {b}, {b}, {b})
            """,
            (team_id, scope_kind, owner_scope_key, gen_id, new_ver, ts),
        )
        return DreamIndexVersion(
            team_id=team_id,
            scope_kind=scope_kind,
            owner_scope_key=owner_scope_key,
            generation_id=gen_id,
            version=new_ver,
            updated_at_utc=ts,
        )
    gen_id = str(existing["generation_id"])
    new_ver = int(existing["version"] or 0) + 1
    conn.execute(
        f"""
        UPDATE dream_index_version
        SET version = {b}, updated_at_utc = {b}
        WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (new_ver, ts, team_id, scope_kind, owner_scope_key),
    )
    return DreamIndexVersion(
        team_id=team_id,
        scope_kind=scope_kind,
        owner_scope_key=owner_scope_key,
        generation_id=gen_id,
        version=new_ver,
        updated_at_utc=ts,
    )


def _next_epoch_inserted_seq_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
) -> int:
    b = dialect.bind
    row = conn.execute(
        f"""
        SELECT MAX(epoch_inserted_seq)
        FROM dream_topic_threads
        WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (team_id, scope_kind, owner_scope_key),
    ).fetchone()
    current = int(row[0]) if row and row[0] is not None else 0
    return current + 1


def _resolve_topic_id_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
    topic_id: str,
) -> tuple[Optional[str], tuple[str, ...]]:
    """Follow ``merged_into_topic_id`` redirects cycle-safely inside the caller's tx."""

    b = dialect.bind
    current = str(topic_id or "").strip()
    if not current:
        return None, ()
    visited: list[str] = []
    seen: set[str] = set()
    for _ in range(MAX_REDIRECT_HOPS + 1):
        if current in seen:
            raise DreamRedirectCycleError(f"Redirect cycle detected at topic_id={current!r}.")
        seen.add(current)
        row = conn.execute(
            f"""
            SELECT topic_id, status, merged_into_topic_id
            FROM dream_topic_threads
            WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
            """,
            (current, team_id, scope_kind, owner_scope_key),
        ).fetchone()
        if row is None:
            return None, tuple(visited)
        target = str(row["merged_into_topic_id"] or "").strip()
        if not target or str(row["status"]) != "merged":
            return str(row["topic_id"]), tuple(visited)
        visited.append(current)
        current = target
    raise DreamRedirectCycleError(
        f"Topic redirect chain exceeded {MAX_REDIRECT_HOPS} hops starting from {topic_id!r}."
    )


def _recompute_decision_timeline_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    topic_id: str,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
    decision_key: str,
    now_ts: str,
) -> tuple[str, ...]:
    """Commutatively replay surviving statement rows for ``(topic_id, decision_key)``.

    Rows are ordered purely by ``(valid_from_utc, source_turn_index, statement_order,
    source_conversation_id, decision_id)`` — never by ``recorded_at_utc`` — so the
    resulting active, superseded, and retracted states are invariant under any
    consolidation arrival order and under any history clean-up.

    A retraction carrying ``target_decision_text`` closes the currently active
    assertion only when its normalized text matches that target; an untargeted
    retraction closes whichever assertion is currently active.

    Returns the ``decision_id``s of retraction statements in this timeline that
    matched no active assertion.
    """

    b = dialect.bind
    rows = conn.execute(
        f"""
        SELECT decision_id, statement_kind, decision_text, target_decision_text,
               target_decision_sha256,
               valid_from_utc, source_turn_index, statement_order, source_conversation_id
        FROM dream_topic_decisions
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
          AND decision_key = {b}
        ORDER BY valid_from_utc ASC, source_turn_index ASC, statement_order ASC,
                 source_conversation_id ASC, decision_id ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key, decision_key),
    ).fetchall()
    if not rows:
        return ()

    n = len(rows)
    statuses: list[str] = ["active"] * n
    sup_by: list[Optional[str]] = [None] * n
    ret_by: list[Optional[str]] = [None] * n
    valid_until: list[Optional[str]] = [None] * n
    unmatched_retractions: list[str] = []

    if decision_key == PENDING_ASSERT_DECISION_KEY:
        for idx, row in enumerate(rows):
            vf = str(row["valid_from_utc"])
            conn.execute(
                f"""
                UPDATE dream_topic_decisions
                SET status = 'superseded',
                    superseded_by_decision_id = NULL,
                    retracted_by_decision_id = NULL,
                    valid_until_utc = {b},
                    updated_at_utc = {b}
                WHERE decision_id = {b}
                """,
                (vf, now_ts, str(row["decision_id"])),
            )
        return ()

    current_active_idx: Optional[int] = None
    for idx, row in enumerate(rows):
        dec_id = str(row["decision_id"])
        kind = str(row["statement_kind"] or "assert")
        vf = str(row["valid_from_utc"])
        if kind == "assert":
            if current_active_idx is not None:
                prev_vf = str(rows[current_active_idx]["valid_from_utc"])
                statuses[current_active_idx] = "superseded"
                sup_by[current_active_idx] = dec_id
                ret_by[current_active_idx] = None
                valid_until[current_active_idx] = max(prev_vf, vf)
            statuses[idx] = "active"
            sup_by[idx] = None
            ret_by[idx] = None
            valid_until[idx] = None
            current_active_idx = idx
        else:
            statuses[idx] = "retracted"
            sup_by[idx] = None
            ret_by[idx] = None
            valid_until[idx] = vf
            matched = False
            if current_active_idx is not None:
                target_sha = str(row["target_decision_sha256"] or "").strip()
                target_norm = _norm_decision_text(row["target_decision_text"])
                prev_text = rows[current_active_idx]["decision_text"]
                if target_sha:
                    target_ok = target_sha == _decision_text_sha256(prev_text)
                elif target_norm:
                    target_ok = target_norm == _norm_decision_text(prev_text)
                else:
                    target_ok = True
                if target_ok:
                    prev_vf = str(rows[current_active_idx]["valid_from_utc"])
                    statuses[current_active_idx] = "retracted"
                    sup_by[current_active_idx] = None
                    ret_by[current_active_idx] = dec_id
                    valid_until[current_active_idx] = max(prev_vf, vf)
                    current_active_idx = None
                    matched = True
            if not matched:
                unmatched_retractions.append(dec_id)

    for idx, row in enumerate(rows):
        conn.execute(
            f"""
            UPDATE dream_topic_decisions
            SET status = {b},
                superseded_by_decision_id = {b},
                retracted_by_decision_id = {b},
                valid_until_utc = {b},
                updated_at_utc = {b}
            WHERE decision_id = {b}
            """,
            (statuses[idx], sup_by[idx], ret_by[idx], valid_until[idx], now_ts, str(row["decision_id"])),
        )
    return tuple(unmatched_retractions)


def _entity_tags_match(tags_a: Sequence[str], tags_b: Sequence[str]) -> bool:
    """Return True when two tag sets share an objective or a matching (repo + pr/issue) entity link."""

    set_a = {str(t or "").strip().casefold() for t in (tags_a or ()) if str(t or "").strip()}
    set_b = {str(t or "").strip().casefold() for t in (tags_b or ()) if str(t or "").strip()}
    objs_a = {t for t in set_a if t.startswith("obj:")}
    objs_b = {t for t in set_b if t.startswith("obj:")}
    if objs_a and objs_b and (objs_a & objs_b):
        return True
    repos_a = {t for t in set_a if t.startswith("repo:")}
    repos_b = {t for t in set_b if t.startswith("repo:")}
    if repos_a and repos_b and (repos_a & repos_b):
        prs_a = {t for t in set_a if t.startswith("pr:")}
        prs_b = {t for t in set_b if t.startswith("pr:")}
        if prs_a and prs_b and (prs_a & prs_b):
            return True
        issues_a = {t for t in set_a if t.startswith("issue:")}
        issues_b = {t for t in set_b if t.startswith("issue:")}
        if issues_a and issues_b and (issues_a & issues_b):
            return True
    return False


def _rebind_orphaned_decision_key_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    topic_id: str,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
    decision_key: str,
    now_ts: str,
) -> Optional[str]:
    """Re-derive ``decision_key`` for surviving rows when every turn that authored it was deleted."""

    if decision_key in PENDING_DECISION_KEYS:
        return None
    b = dialect.bind
    rows = conn.execute(
        f"""
        SELECT decision_id, own_decision_key
        FROM dream_topic_decisions
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
          AND decision_key = {b}
        ORDER BY valid_from_utc ASC, source_turn_index ASC, statement_order ASC,
                 source_conversation_id ASC, decision_id ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key, decision_key),
    ).fetchall()
    if not rows:
        return None
    own_keys = [str(r["own_decision_key"] or "").strip() for r in rows]
    # If any surviving row authored decision_key in its own turn, keep decision_key intact.
    if any(k == decision_key for k in own_keys):
        return None
    candidate_key = next((k for k in own_keys if k), "")
    if not candidate_key:
        return None
    existing_keys = {
        str(r["decision_key"])
        for r in conn.execute(
            f"""
            SELECT DISTINCT decision_key
            FROM dream_topic_decisions
            WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
            """,
            (topic_id, team_id, scope_kind, owner_scope_key),
        ).fetchall()
    }
    new_key = candidate_key
    if new_key in existing_keys and new_key != decision_key:
        earliest_id = str(rows[0]["decision_id"])
        new_key = normalize_dream_slug(f"{candidate_key}-{earliest_id[-6:]}", fallback=f"decision-{earliest_id[-6:]}")
    conn.execute(
        f"""
        UPDATE dream_topic_decisions
        SET decision_key = {b}, updated_at_utc = {b}
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
          AND decision_key = {b}
        """,
        (new_key, now_ts, topic_id, team_id, scope_kind, owner_scope_key, decision_key),
    )
    return new_key


def _resolve_deferred_decision_links_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    topic_id: str,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
    now_ts: str,
) -> tuple[set[str], dict[str, tuple[str, str]], set[str]]:
    """Bind deferred out-of-order retractions/replacements across ``topic_id`` and entity-linked topics.

    Returns ``(extra_touched_keys_on_topic, rebound_retraction_targets_by_id, unmatched_other_topic_retraction_ids)``.
    """

    b = dialect.bind
    cur_topic_row = conn.execute(
        f"""
        SELECT tags_json
        FROM dream_topic_threads
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchone()
    cur_topic_tags = list(_json_loads(cur_topic_row["tags_json"], []) or []) if cur_topic_row is not None else []
    linked_topic_ids: set[str] = {topic_id}
    if cur_topic_tags:
        other_topics = conn.execute(
            f"""
            SELECT topic_id, tags_json
            FROM dream_topic_threads
            WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
              AND status IN ('active', 'dormant') AND topic_id != {b}
            """,
            (team_id, scope_kind, owner_scope_key, topic_id),
        ).fetchall()
        for ot in other_topics:
            ot_tags = list(_json_loads(ot["tags_json"], []) or [])
            if _entity_tags_match(cur_topic_tags, ot_tags):
                linked_topic_ids.add(str(ot["topic_id"]))

    tid_list = sorted(linked_topic_ids)
    tid_marks = ", ".join(b for _ in tid_list)
    deferred_rows = conn.execute(
        f"""
        SELECT decision_id, topic_id, statement_kind, decision_key, decision_text, deferred_target_fragment,
               target_decision_sha256, allow_cross_topic_rebind,
               valid_from_utc, source_turn_index, statement_order, source_conversation_id
        FROM dream_topic_decisions
        WHERE topic_id IN ({tid_marks}) AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
          AND deferred_target_fragment IS NOT NULL AND deferred_target_fragment != ''
        ORDER BY valid_from_utc ASC, source_turn_index ASC, statement_order ASC,
                 source_conversation_id ASC, decision_id ASC
        """,
        (*tid_list, team_id, scope_kind, owner_scope_key),
    ).fetchall()
    if not deferred_rows:
        return set(), {}, set()

    assert_rows = conn.execute(
        f"""
        SELECT decision_id, topic_id, decision_key, decision_text,
               valid_from_utc, source_turn_index, statement_order, source_conversation_id
        FROM dream_topic_decisions
        WHERE topic_id IN ({tid_marks}) AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
          AND statement_kind = 'assert' AND decision_key != {b}
        ORDER BY valid_from_utc ASC, source_turn_index ASC, statement_order ASC,
                 source_conversation_id ASC, decision_id ASC
        """,
        (*tid_list, team_id, scope_kind, owner_scope_key, PENDING_ASSERT_DECISION_KEY),
    ).fetchall()
    if not assert_rows:
        return set(), {}, set()

    def _order_key(r: Any) -> tuple[str, int, int, str, str]:
        return (
            str(r["valid_from_utc"]),
            int(r["source_turn_index"] or 0),
            int(r["statement_order"] or 0),
            str(r["source_conversation_id"] or ""),
            str(r["decision_id"]),
        )

    assert_entries: list[dict[str, Any]] = [
        {
            "decision_id": str(r["decision_id"]),
            "topic_id": str(r["topic_id"]),
            "decision_key": str(r["decision_key"]),
            "decision_text": str(r["decision_text"] or ""),
            "valid_from_utc": str(r["valid_from_utc"]),
            "source_turn_index": int(r["source_turn_index"] or 0),
            "statement_order": int(r["statement_order"] or 0),
            "source_conversation_id": str(r["source_conversation_id"] or ""),
        }
        for r in assert_rows
    ]
    assert_entry_by_id: dict[str, dict[str, Any]] = {e["decision_id"]: e for e in assert_entries}

    touched: set[str] = set()
    rebound_retractions: dict[str, tuple[str, str]] = {}
    other_timelines_to_recompute: set[tuple[str, str]] = set()
    for drow in deferred_rows:
        frag = str(drow["deferred_target_fragment"] or "").strip()
        if not frag:
            continue
        did = str(drow["decision_id"])
        src_tid = str(drow["topic_id"])
        dkind = str(drow["statement_kind"] or "assert")
        dkey = str(drow["decision_key"])
        dord = _order_key(drow)
        d_conv = str(drow["source_conversation_id"] or "")
        allow_cross = bool(drow["allow_cross_topic_rebind"])

        matched_same_conv = None
        matched_any = None
        for arow in assert_entries:
            if arow["decision_id"] == did:
                continue
            if _order_key(arow) >= dord:
                break
            atid = arow["topic_id"]
            if atid != src_tid and not allow_cross:
                continue
            akey = arow["decision_key"]
            atext = arow["decision_text"]
            if _deferred_target_matches_assertion(frag, akey, atext):
                matched_any = arow
                if d_conv and arow["source_conversation_id"] == d_conv:
                    matched_same_conv = arow

        if matched_same_conv is not None:
            # Prefer a newer matching assertion on the same topic AND key as the conversation's own
            # match (handling interleaved conversations on one timeline) without jumping to another
            # topic or cancelling a different decision key on the same topic.
            same_conv_tid = matched_same_conv["topic_id"]
            same_conv_key = matched_same_conv["decision_key"]
            matched_on_same_conv_topic = None
            for arow in assert_entries:
                if arow["decision_id"] == did:
                    continue
                if _order_key(arow) >= dord:
                    break
                if arow["topic_id"] != same_conv_tid or arow["decision_key"] != same_conv_key:
                    continue
                if _deferred_target_matches_assertion(frag, arow["decision_key"], arow["decision_text"]):
                    matched_on_same_conv_topic = arow
            matched_assert = matched_on_same_conv_topic if matched_on_same_conv_topic is not None else matched_same_conv
        else:
            matched_assert = matched_any
        if matched_assert is None:
            continue

        target_tid = matched_assert["topic_id"]
        moved_topic = src_tid != target_tid

        # Once a deferred row is already matched to an earlier assertion on its current topic,
        # never move it backwards to an older assertion (only move forward to a strictly newer target).
        if dkey not in PENDING_DECISION_KEYS:
            cur_asserts = conn.execute(
                f"""
                SELECT decision_id, decision_key, decision_text,
                       valid_from_utc, source_turn_index, statement_order, source_conversation_id
                FROM dream_topic_decisions
                WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND decision_key = {b} AND statement_kind = 'assert'
                ORDER BY valid_from_utc ASC, source_turn_index ASC, statement_order ASC,
                         source_conversation_id ASC, decision_id ASC
                """,
                (src_tid, team_id, scope_kind, owner_scope_key, dkey),
            ).fetchall()
            cur_target = None
            cur_sha = str(drow["target_decision_sha256"] or "").strip()
            for crow in cur_asserts:
                if str(crow["decision_id"]) == did:
                    continue
                if _order_key(crow) >= dord:
                    break
                if dkind == "retract" and cur_sha:
                    if _decision_text_sha256(crow["decision_text"]) == cur_sha:
                        cur_target = crow
                elif _deferred_target_matches_assertion(frag, str(crow["decision_key"]), str(crow["decision_text"] or "")):
                    cur_target = crow
            if cur_target is not None and _order_key(matched_assert) <= _order_key(cur_target):
                continue

        target_key = matched_assert["decision_key"]
        target_sha = _decision_text_sha256(matched_assert["decision_text"])
        cur_sha_existing = str(drow["target_decision_sha256"] or "").strip()
        if dkind == "retract":
            if (
                moved_topic
                or dkey != target_key
                or dkey == PENDING_RETRACT_DECISION_KEY
                or (target_sha and cur_sha_existing != target_sha)
            ):
                conn.execute(
                    f"""
                    UPDATE dream_topic_decisions
                    SET topic_id = {b},
                        decision_key = {b},
                        target_decision_sha256 = {b},
                        target_decision_text = NULL,
                        updated_at_utc = {b}
                    WHERE decision_id = {b}
                    """,
                    (target_tid, target_key, target_sha, now_ts, did),
                )
                if src_tid == topic_id:
                    touched.add(dkey)
                else:
                    other_timelines_to_recompute.add((src_tid, dkey))
                if target_tid == topic_id:
                    touched.add(target_key)
                else:
                    other_timelines_to_recompute.add((target_tid, target_key))
                rebound_retractions[did] = (target_tid, target_key)
        elif moved_topic or dkey != target_key:
            conn.execute(
                f"""
                UPDATE dream_topic_decisions
                SET topic_id = {b},
                    decision_key = {b},
                    updated_at_utc = {b}
                WHERE decision_id = {b}
                """,
                (target_tid, target_key, now_ts, did),
            )
            # Keep the in-memory assertion list synchronized so later deferred rows in a multi-step
            # chain (e.g. A -> B -> C or A -> drop+switch B -> drop B) bind in this same pass.
            existing_entry = assert_entry_by_id.get(did)
            if existing_entry is not None:
                existing_entry["topic_id"] = target_tid
                existing_entry["decision_key"] = target_key
            else:
                new_entry = {
                    "decision_id": did,
                    "topic_id": target_tid,
                    "decision_key": target_key,
                    "decision_text": str(drow["decision_text"] or ""),
                    "valid_from_utc": str(drow["valid_from_utc"]),
                    "source_turn_index": int(drow["source_turn_index"] or 0),
                    "statement_order": int(drow["statement_order"] or 0),
                    "source_conversation_id": str(drow["source_conversation_id"] or ""),
                }
                assert_entry_by_id[did] = new_entry
                assert_entries.append(new_entry)
                assert_entries.sort(key=_order_key)
            if src_tid == topic_id:
                touched.add(dkey)
            else:
                other_timelines_to_recompute.add((src_tid, dkey))
            if target_tid == topic_id:
                touched.add(target_key)
            else:
                other_timelines_to_recompute.add((target_tid, target_key))

    other_topics_refreshed: set[str] = set()
    unmatched_other_rebounds: set[str] = set()
    for otid, okey in sorted(other_timelines_to_recompute):
        unmatched_other_rebounds.update(
            _recompute_decision_timeline_in_tx(
                conn,
                dialect,
                topic_id=otid,
                team_id=team_id,
                scope_kind=scope_kind,
                owner_scope_key=owner_scope_key,
                decision_key=okey,
                now_ts=now_ts,
            )
        )
        other_topics_refreshed.add(otid)
    for otid in sorted(other_topics_refreshed):
        _refresh_topic_pretokenized_in_tx(
            conn,
            dialect,
            topic_id=otid,
            team_id=team_id,
            scope_kind=scope_kind,
            owner_scope_key=owner_scope_key,
        )
    return touched, rebound_retractions, unmatched_other_rebounds


def _refresh_topic_pretokenized_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    topic_id: str,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
) -> None:
    """Recompute and persist ``pretokenized_text`` for one topic from current rows."""

    b = dialect.bind
    topic = conn.execute(
        f"""
        SELECT title, slug, tags_json, summary_text
        FROM dream_topic_threads
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchone()
    if topic is None:
        return
    dec_rows = conn.execute(
        f"""
        SELECT decision_text
        FROM dream_topic_decisions
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
          AND status = 'active' AND statement_kind = 'assert'
        ORDER BY valid_from_utc ASC, decision_id ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchall()
    alias_rows = conn.execute(
        f"""
        SELECT alias_tag
        FROM dream_tag_aliases
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        ORDER BY alias_tag ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchall()
    pretok = build_pretokenized_text(
        title=str(topic["title"] or ""),
        slug=str(topic["slug"] or ""),
        tags=_json_loads(topic["tags_json"], []),
        summary_text=str(topic["summary_text"] or ""),
        active_decision_texts=[str(r["decision_text"] or "") for r in dec_rows],
        alias_tags=[str(r["alias_tag"] or "") for r in alias_rows],
    )
    conn.execute(
        f"""
        UPDATE dream_topic_threads
        SET pretokenized_text = {b}
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (pretok, topic_id, team_id, scope_kind, owner_scope_key),
    )


def _rebuild_topic_from_intact_episodes_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    topic_id: str,
    team_id: str,
    scope_kind: str,
    owner_scope_key: str,
    now_ts: str,
) -> tuple[bool, int, int, int, int, set[str]]:
    """Rebuild one topic strictly from surviving intact episodes, or delete it and its redirects if none remain.

    Returns ``(deleted_topic, deleted_decisions, deleted_cues, deleted_aliases, deleted_edges, relocated_home_topics)``.
    """

    b = dialect.bind
    ep_rows = conn.execute(
        f"""
        SELECT episode_id, conversation_id, episode_title, episode_summary, open_loops_json,
               tags_json, citations_json, external_content_tainted, taint_sources_json,
               started_at_utc, ended_at_utc, topic_title, topic_slug
        FROM dream_topic_episodes
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        ORDER BY ended_at_utc ASC, episode_id ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchall()

    if not ep_rows:
        # Before deleting an empty topic, relocate any surviving decisions that had moved here from
        # an intact episode on another topic back to their own episode's topic and replay timelines.
        surviving_moved = conn.execute(
            f"""
            SELECT d.decision_id, d.decision_key, d.own_decision_key,
                   ep.topic_id AS home_topic_id
            FROM dream_topic_decisions d
            JOIN dream_topic_episodes ep
              ON ep.episode_id = d.episode_id
             AND ep.team_id = d.team_id
             AND ep.scope_kind = d.scope_kind
             AND ep.owner_scope_key = d.owner_scope_key
            WHERE d.topic_id = {b}
              AND d.team_id = {b}
              AND d.scope_kind = {b}
              AND d.owner_scope_key = {b}
              AND ep.topic_id != {b}
            ORDER BY d.valid_from_utc ASC, d.source_turn_index ASC, d.statement_order ASC,
                     d.source_conversation_id ASC, d.decision_id ASC
            """,
            (topic_id, team_id, scope_kind, owner_scope_key, topic_id),
        ).fetchall()
        restored_timelines: set[tuple[str, str]] = set()
        for mrow in surviving_moved:
            did = str(mrow["decision_id"])
            old_key = str(mrow["decision_key"])
            own_key = str(mrow["own_decision_key"] or "").strip()
            home_tid = str(mrow["home_topic_id"])
            new_key = old_key if old_key in PENDING_DECISION_KEYS else (own_key or old_key)
            conn.execute(
                f"""
                UPDATE dream_topic_decisions
                SET topic_id = {b},
                    decision_key = {b},
                    superseded_by_decision_id = NULL,
                    retracted_by_decision_id = NULL,
                    target_decision_sha256 = NULL,
                    target_decision_text = NULL,
                    updated_at_utc = {b}
                WHERE decision_id = {b}
                """,
                (home_tid, new_key, now_ts, did),
            )
            restored_timelines.add((home_tid, new_key))
        refreshed_home_topics: set[str] = set()
        for htid, hkey in sorted(restored_timelines):
            _recompute_decision_timeline_in_tx(
                conn,
                dialect,
                topic_id=htid,
                team_id=team_id,
                scope_kind=scope_kind,
                owner_scope_key=owner_scope_key,
                decision_key=hkey,
                now_ts=now_ts,
            )
            refreshed_home_topics.add(htid)
        for htid in sorted(refreshed_home_topics):
            _refresh_topic_pretokenized_in_tx(
                conn,
                dialect,
                topic_id=htid,
                team_id=team_id,
                scope_kind=scope_kind,
                owner_scope_key=owner_scope_key,
            )

        cur_cues = conn.execute(
            f"DELETE FROM dream_topic_cues WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
            (topic_id, team_id, scope_kind, owner_scope_key),
        )
        cur_dec = conn.execute(
            f"DELETE FROM dream_topic_decisions WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
            (topic_id, team_id, scope_kind, owner_scope_key),
        )
        cur_alias = conn.execute(
            f"DELETE FROM dream_tag_aliases WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
            (topic_id, team_id, scope_kind, owner_scope_key),
        )
        cur_edges = conn.execute(
            f"""
            DELETE FROM dream_topic_edges
            WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
              AND (src_topic_id = {b} OR dst_topic_id = {b})
            """,
            (team_id, scope_kind, owner_scope_key, topic_id, topic_id),
        )
        conn.execute(
            f"""
            DELETE FROM dream_topic_threads
            WHERE merged_into_topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
            """,
            (topic_id, team_id, scope_kind, owner_scope_key),
        )
        conn.execute(
            f"DELETE FROM dream_topic_threads WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
            (topic_id, team_id, scope_kind, owner_scope_key),
        )
        return (
            True,
            max(0, int(cur_dec.rowcount or 0)),
            max(0, int(cur_cues.rowcount or 0)),
            max(0, int(cur_alias.rowcount or 0)),
            max(0, int(cur_edges.rowcount or 0)),
            refreshed_home_topics,
        )

    summaries: list[str] = []
    open_loops: list[str] = []
    tags: list[str] = []
    taint_sources: list[str] = []
    tainted = False
    linked: dict[str, list[str]] = {}
    origin_topic_title = ""
    origin_topic_slug = ""
    fallback_ep_title = ""
    first_seen = str(ep_rows[0]["started_at_utc"])
    last_active = str(ep_rows[-1]["ended_at_utc"])

    for ep in ep_rows:
        if not origin_topic_title:
            ep_orig_title = str(ep["topic_title"] or "").strip()
            if ep_orig_title:
                origin_topic_title = ep_orig_title
        if not origin_topic_slug:
            ep_orig_slug = str(ep["topic_slug"] or "").strip()
            if ep_orig_slug:
                origin_topic_slug = ep_orig_slug
        ep_title = str(ep["episode_title"] or "").strip()
        if ep_title:
            fallback_ep_title = ep_title
        ep_sum = str(ep["episode_summary"] or "").strip()
        if ep_sum:
            summaries.append(ep_sum)
        open_loops.extend(str(x).strip() for x in (_json_loads(ep["open_loops_json"], []) or []) if str(x).strip())
        tags.extend(str(x).strip() for x in (_json_loads(ep["tags_json"], []) or []) if str(x).strip())
        if bool(ep["external_content_tainted"]):
            tainted = True
        taint_sources.extend(
            str(x).strip() for x in (_json_loads(ep["taint_sources_json"], []) or []) if str(x).strip()
        )
        cites = _json_loads(ep["citations_json"], {})
        if isinstance(cites, Mapping):
            linked = _merge_linked_records(linked, cites)
        conv_id = str(ep["conversation_id"] or "").strip()
        if conv_id:
            linked = _merge_linked_records(linked, {"conversation_ids": [conv_id]})

    surviving_tags = list(_clean_str_tuple(tags, max_items=32, keep_newest=True))
    surviving_loops = list(_clean_str_tuple(open_loops, max_items=24, keep_newest=True))
    surviving_taint_sources = list(_clean_str_tuple(taint_sources, max_items=64, keep_newest=True))
    rebuilt_title = origin_topic_title or fallback_ep_title
    if not rebuilt_title:
        if surviving_tags:
            rebuilt_title = surviving_tags[0].replace("-", " ").replace("_", " ").title()
        elif summaries:
            rebuilt_title = summaries[-1][:80].strip()
        else:
            rebuilt_title = f"Topic {topic_id[-8:]}"
    rebuilt_slug = origin_topic_slug or normalize_dream_slug(rebuilt_title, fallback=normalize_dream_slug(topic_id))

    surviving_ep_ids = {str(ep["episode_id"]) for ep in ep_rows}
    alias_rows = conn.execute(
        f"""
        SELECT alias_tag, episode_id
        FROM dream_tag_aliases
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchall()
    deleted_aliases = 0
    kept_aliases: list[str] = []
    for arow in alias_rows:
        a_ep = str(arow["episode_id"] or "").strip()
        if not a_ep or a_ep not in surviving_ep_ids:
            conn.execute(
                f"""
                DELETE FROM dream_tag_aliases
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b} AND alias_tag = {b}
                """,
                (team_id, scope_kind, owner_scope_key, str(arow["alias_tag"])),
            )
            deleted_aliases += 1
        else:
            kept_aliases.append(str(arow["alias_tag"]))

    dec_rows = conn.execute(
        f"""
        SELECT status, statement_kind, decision_text, external_content_tainted, taint_sources_json
        FROM dream_topic_decisions
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        ORDER BY valid_from_utc ASC, decision_id ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchall()
    active_decision_texts: list[str] = []
    for drow in dec_rows:
        if str(drow["status"]) == "active" and str(drow["statement_kind"] or "assert") == "assert":
            dtxt = str(drow["decision_text"] or "").strip()
            if dtxt:
                active_decision_texts.append(dtxt)
        if bool(drow["external_content_tainted"]):
            tainted = True
            surviving_taint_sources = list(
                _clean_str_tuple(
                    [*surviving_taint_sources, *(_json_loads(drow["taint_sources_json"], []) or [])],
                    max_items=64,
                )
            )

    # Keep rebuilt_summary strictly from episode summaries; build_pretokenized_text appends
    # active_decision_texts once, matching the initial commit path for exact score restoration.
    rebuilt_summary = " | ".join(part for part in summaries[-6:] if part)[:1200]

    pretok = build_pretokenized_text(
        title=rebuilt_title,
        slug=rebuilt_slug,
        tags=surviving_tags,
        summary_text=rebuilt_summary,
        active_decision_texts=active_decision_texts,
        alias_tags=kept_aliases,
    )
    conn.execute(
        f"""
        UPDATE dream_topic_threads
        SET slug = {b},
            title = {b},
            summary_text = {b},
            open_loops_json = {b},
            tags_json = {b},
            linked_records_json = {b},
            external_content_tainted = {b},
            taint_sources_json = {b},
            first_seen_at_utc = {b},
            last_active_at_utc = {b},
            pretokenized_text = {b},
            card_embedding = NULL,
            card_embedding_scale = NULL,
            card_embedding_dim = NULL,
            needs_resynthesis = 1,
            summary_rebuilt_at_utc = {b},
            updated_at_utc = {b}
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (
            rebuilt_slug,
            rebuilt_title,
            rebuilt_summary,
            _json_dumps(surviving_loops),
            _json_dumps(surviving_tags),
            _json_dumps(linked),
            1 if tainted else 0,
            _json_dumps(surviving_taint_sources),
            first_seen,
            last_active,
            pretok,
            now_ts,
            now_ts,
            topic_id,
            team_id,
            scope_kind,
            owner_scope_key,
        ),
    )
    return False, 0, 0, deleted_aliases, 0, set()


class DreamTopicRepository(DualBackendStore):
    """Dual-backend repository for the bi-temporal personal Dream topic graph."""

    def __init__(self, settings: StorageSettings, *, logger_: Optional[logging.Logger] = None) -> None:
        self._init_storage(settings)
        self._logger = logger_ or logger
        self._init_schema()

    def _init_schema(self) -> None:
        blob_type = "BYTEA" if self.dialect is POSTGRES else "BLOB"
        with self._connect() as conn:
            conn.begin_write()
            begin_schema_setup(conn, __name__)
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS dream_topic_threads (
                    topic_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    scope_kind TEXT NOT NULL DEFAULT 'personal',
                    owner_scope_key TEXT NOT NULL,
                    slug TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    summary_text TEXT NOT NULL DEFAULT '',
                    open_loops_json TEXT NOT NULL DEFAULT '[]',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    linked_records_json TEXT NOT NULL DEFAULT '{{}}',
                    external_content_tainted INTEGER NOT NULL DEFAULT 0,
                    taint_sources_json TEXT NOT NULL DEFAULT '[]',
                    merged_into_topic_id TEXT,
                    activation_score REAL NOT NULL DEFAULT 1.0,
                    touch_count INTEGER NOT NULL DEFAULT 0,
                    touches_since_synthesis INTEGER NOT NULL DEFAULT 0,
                    needs_resynthesis INTEGER NOT NULL DEFAULT 0,
                    summary_rebuilt_at_utc TEXT,
                    first_seen_at_utc TEXT NOT NULL,
                    last_active_at_utc TEXT NOT NULL,
                    epoch_inserted_seq INTEGER NOT NULL DEFAULT 0,
                    pretokenized_text TEXT NOT NULL DEFAULT '',
                    card_embedding {blob_type},
                    card_embedding_scale REAL,
                    card_embedding_dim INTEGER,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    sensitivity TEXT,
                    sensitivity_set_by TEXT,
                    sensitivity_told_at_utc TEXT
                )
                """
            )
            for column_name in ("sensitivity", "sensitivity_set_by", "sensitivity_told_at_utc"):
                ensure_column(conn, "dream_topic_threads", column_name, "TEXT", logger=self._logger)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_threads_owner "
                "ON dream_topic_threads(team_id, scope_kind, owner_scope_key, status, epoch_inserted_seq)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_threads_slug "
                "ON dream_topic_threads(team_id, scope_kind, owner_scope_key, slug)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dream_topic_episodes (
                    episode_id TEXT PRIMARY KEY,
                    topic_id TEXT NOT NULL,
                    team_id TEXT NOT NULL,
                    scope_kind TEXT NOT NULL DEFAULT 'personal',
                    owner_scope_key TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    turn_indices_json TEXT NOT NULL,
                    episode_title TEXT NOT NULL DEFAULT '',
                    episode_summary TEXT NOT NULL DEFAULT '',
                    topic_title TEXT,
                    topic_slug TEXT,
                    open_loops_json TEXT NOT NULL DEFAULT '[]',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    citations_json TEXT NOT NULL DEFAULT '{}',
                    external_content_tainted INTEGER NOT NULL DEFAULT 0,
                    taint_sources_json TEXT NOT NULL DEFAULT '[]',
                    started_at_utc TEXT NOT NULL,
                    ended_at_utc TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_episodes_topic "
                "ON dream_topic_episodes(topic_id, ended_at_utc)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_episodes_conv "
                "ON dream_topic_episodes(team_id, scope_kind, owner_scope_key, conversation_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dream_topic_decisions (
                    decision_id TEXT PRIMARY KEY,
                    topic_id TEXT NOT NULL,
                    episode_id TEXT,
                    team_id TEXT NOT NULL,
                    scope_kind TEXT NOT NULL DEFAULT 'personal',
                    owner_scope_key TEXT NOT NULL,
                    source_conversation_id TEXT NOT NULL DEFAULT '',
                    source_turn_index INTEGER NOT NULL DEFAULT 0,
                    statement_kind TEXT NOT NULL DEFAULT 'assert',
                    statement_order INTEGER NOT NULL DEFAULT 0,
                    decision_key TEXT NOT NULL,
                    decision_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by_decision_id TEXT,
                    retracted_by_decision_id TEXT,
                    target_decision_text TEXT,
                    target_decision_sha256 TEXT,
                    deferred_target_fragment TEXT,
                    own_decision_key TEXT,
                    allow_cross_topic_rebind INTEGER NOT NULL DEFAULT 0,
                    retraction_reason TEXT,
                    external_content_tainted INTEGER NOT NULL DEFAULT 0,
                    taint_sources_json TEXT NOT NULL DEFAULT '[]',
                    valid_from_utc TEXT NOT NULL,
                    valid_until_utc TEXT,
                    recorded_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            ensure_column(
                conn,
                "dream_topic_decisions",
                "target_decision_sha256",
                "TEXT",
                logger=self._logger,
            )
            ensure_column(
                conn,
                "dream_topic_decisions",
                "deferred_target_fragment",
                "TEXT",
                logger=self._logger,
            )
            ensure_column(
                conn,
                "dream_topic_decisions",
                "own_decision_key",
                "TEXT",
                logger=self._logger,
            )
            ensure_column(
                conn,
                "dream_topic_decisions",
                "allow_cross_topic_rebind",
                "INTEGER NOT NULL DEFAULT 0",
                logger=self._logger,
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_decisions_topic_status "
                "ON dream_topic_decisions(topic_id, status, valid_from_utc)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_decisions_topic_key "
                "ON dream_topic_decisions(topic_id, decision_key, valid_from_utc)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_decisions_source "
                "ON dream_topic_decisions(team_id, scope_kind, owner_scope_key, source_conversation_id, source_turn_index)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_decisions_episode "
                "ON dream_topic_decisions(episode_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dream_topic_edges (
                    edge_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    scope_kind TEXT NOT NULL DEFAULT 'personal',
                    owner_scope_key TEXT NOT NULL,
                    src_topic_id TEXT NOT NULL,
                    dst_topic_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_edges_owner "
                "ON dream_topic_edges(team_id, scope_kind, owner_scope_key, src_topic_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dream_tag_aliases (
                    team_id TEXT NOT NULL,
                    scope_kind TEXT NOT NULL DEFAULT 'personal',
                    owner_scope_key TEXT NOT NULL,
                    alias_tag TEXT NOT NULL,
                    canonical_tag TEXT NOT NULL,
                    topic_id TEXT,
                    episode_id TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (team_id, scope_kind, owner_scope_key, alias_tag)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_tag_aliases_topic "
                "ON dream_tag_aliases(topic_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_tag_aliases_episode "
                "ON dream_tag_aliases(episode_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dream_topic_cues (
                    cue_id TEXT PRIMARY KEY,
                    topic_id TEXT NOT NULL,
                    episode_id TEXT NOT NULL,
                    team_id TEXT NOT NULL,
                    scope_kind TEXT NOT NULL DEFAULT 'personal',
                    owner_scope_key TEXT NOT NULL,
                    source_conversation_id TEXT NOT NULL DEFAULT '',
                    source_turn_index INTEGER NOT NULL DEFAULT 0,
                    cue_word TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    created_at_utc TEXT NOT NULL,
                    UNIQUE (topic_id, episode_id, source_conversation_id, source_turn_index, cue_word, origin)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_cues_topic "
                "ON dream_topic_cues(topic_id, origin)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_cues_episode "
                "ON dream_topic_cues(episode_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_cues_source "
                "ON dream_topic_cues(team_id, scope_kind, owner_scope_key, source_conversation_id, source_turn_index)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dream_index_version (
                    team_id TEXT NOT NULL,
                    scope_kind TEXT NOT NULL DEFAULT 'personal',
                    owner_scope_key TEXT NOT NULL,
                    generation_id TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 0,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (team_id, scope_kind, owner_scope_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dream_topic_held_rows (
                    held_row_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    person_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    source_table TEXT NOT NULL,
                    row_json TEXT NOT NULL,
                    held_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_held_rows_person "
                "ON dream_topic_held_rows(team_id, person_id, position)"
            )
            conn.commit()

    # -- Index version & ranker snapshot reads ------------------------------------------

    def get_index_version(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> Optional[DreamIndexVersion]:
        """Return the owner's 1-row ``(generation_id, version)`` counter, or None when absent."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        b = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT team_id, scope_kind, owner_scope_key, generation_id, version, updated_at_utc
                FROM dream_index_version
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (clean_team, clean_scope, clean_owner),
            ).fetchone()
        if row is None:
            return None
        return DreamIndexVersion(
            team_id=str(row["team_id"]),
            scope_kind=str(row["scope_kind"]),
            owner_scope_key=str(row["owner_scope_key"]),
            generation_id=str(row["generation_id"]),
            version=int(row["version"] or 0),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    def get_index_versions_batch(
        self,
        *,
        keys: Sequence[tuple[str, str, str]],
    ) -> dict[tuple[str, str, str], tuple[str, int]]:
        """Fetch ``(generation_id, version)`` for a bounded batch of personal owner keys in one query."""

        clean_keys: list[tuple[str, str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for raw_team, raw_scope, raw_owner in keys or ():
            clean = require_personal_scope(raw_team, raw_owner, scope_kind=raw_scope)
            if clean not in seen:
                seen.add(clean)
                clean_keys.append(clean)
        if not clean_keys:
            return {}
        b = self.dialect.bind
        predicates: list[str] = []
        params: list[Any] = []
        for team_id, scope_kind, owner_scope_key in clean_keys:
            predicates.append(f"(team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b})")
            params.extend((team_id, scope_kind, owner_scope_key))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT team_id, scope_kind, owner_scope_key, generation_id, version
                FROM dream_index_version
                WHERE {' OR '.join(predicates)}
                """,
                tuple(params),
            ).fetchall()
        return {
            (str(r["team_id"]), str(r["scope_kind"]), str(r["owner_scope_key"])): (
                str(r["generation_id"]),
                int(r["version"] or 0),
            )
            for r in rows
        }

    def load_owner_ranker_snapshot(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> DreamOwnerRankerSnapshot:
        """Load one owner's version, active/dormant topics, decisions, cues, and aliases consistently."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        b = self.dialect.bind
        with self._connect() as conn:
            # Read all five tables in one consistent snapshot transaction so concurrent
            # consolidation, clean-up, or departure holds cannot mix pre/post state.
            if self.dialect == POSTGRES:
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            elif not getattr(conn, "in_transaction", False):
                conn.execute("BEGIN DEFERRED")
            try:
                ver_row = conn.execute(
                    f"""
                    SELECT team_id, scope_kind, owner_scope_key, generation_id, version, updated_at_utc
                    FROM dream_index_version
                    WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                    """,
                    (clean_team, clean_scope, clean_owner),
                ).fetchone()
                index_version = (
                    DreamIndexVersion(
                        team_id=str(ver_row["team_id"]),
                        scope_kind=str(ver_row["scope_kind"]),
                        owner_scope_key=str(ver_row["owner_scope_key"]),
                        generation_id=str(ver_row["generation_id"]),
                        version=int(ver_row["version"] or 0),
                        updated_at_utc=str(ver_row["updated_at_utc"]),
                    )
                    if ver_row is not None
                    else None
                )
                topic_rows = conn.execute(
                    f"""
                    SELECT *
                    FROM dream_topic_threads
                    WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                      AND status IN ('active', 'dormant')
                    ORDER BY epoch_inserted_seq ASC, topic_id ASC
                    """,
                    (clean_team, clean_scope, clean_owner),
                ).fetchall()
                topics = tuple(_row_to_topic(r) for r in topic_rows)
                dec_rows = conn.execute(
                    f"""
                    SELECT *
                    FROM dream_topic_decisions
                    WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                      AND decision_key NOT IN ({b}, {b})
                    ORDER BY valid_from_utc ASC, source_turn_index ASC, statement_order ASC, decision_id ASC
                    """,
                    (
                        clean_team,
                        clean_scope,
                        clean_owner,
                        PENDING_ASSERT_DECISION_KEY,
                        PENDING_RETRACT_DECISION_KEY,
                    ),
                ).fetchall()
                cue_rows = conn.execute(
                    f"""
                    SELECT *
                    FROM dream_topic_cues
                    WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                    ORDER BY created_at_utc ASC, cue_id ASC
                    """,
                    (clean_team, clean_scope, clean_owner),
                ).fetchall()
                alias_rows = conn.execute(
                    f"""
                    SELECT topic_id, alias_tag
                    FROM dream_tag_aliases
                    WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                      AND topic_id IS NOT NULL
                    ORDER BY alias_tag ASC
                    """,
                    (clean_team, clean_scope, clean_owner),
                ).fetchall()
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        decisions_by_topic: dict[str, list[DreamDecisionRecord]] = {}
        for drow in dec_rows:
            rec = _row_to_decision(drow)
            decisions_by_topic.setdefault(rec.topic_id, []).append(rec)
        cues_by_topic: dict[str, list[DreamCueRecord]] = {}
        for crow in cue_rows:
            rec = _row_to_cue(crow)
            cues_by_topic.setdefault(rec.topic_id, []).append(rec)
        aliases_by_topic: dict[str, list[str]] = {}
        for arow in alias_rows:
            tid = str(arow["topic_id"] or "")
            if tid:
                aliases_by_topic.setdefault(tid, []).append(str(arow["alias_tag"]))

        return DreamOwnerRankerSnapshot(
            index_version=index_version,
            topics=topics,
            decisions_by_topic={k: tuple(v) for k, v in decisions_by_topic.items()},
            cues_by_topic={k: tuple(v) for k, v in cues_by_topic.items()},
            aliases_by_topic={k: tuple(v) for k, v in aliases_by_topic.items()},
        )

    # -- Topic Lookup, Updates, Merges & Redirect Resolution ----------------------------

    def resolve_topic_id(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: str,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> tuple[Optional[str], tuple[str, ...]]:
        """Resolve ``merged_into_topic_id`` redirects to the canonical topic ID."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        with self._connect() as conn:
            return _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=topic_id,
            )

    def get_topic(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: str,
        resolve_redirect: bool = True,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> Optional[DreamTopicRecord]:
        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        b = self.dialect.bind
        with self._connect() as conn:
            target_id = str(topic_id or "").strip()
            if resolve_redirect:
                resolved, _hops = _resolve_topic_id_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                    topic_id=target_id,
                )
                if not resolved:
                    return None
                target_id = resolved
            row = conn.execute(
                f"""
                SELECT *
                FROM dream_topic_threads
                WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (target_id, clean_team, clean_scope, clean_owner),
            ).fetchone()
        return _row_to_topic(row) if row is not None else None

    def get_topic_by_slug(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        slug: str,
        statuses: Sequence[str] = ("active", "dormant"),
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> Optional[DreamTopicRecord]:
        """Look up one owner's topic directly by normalized slug without hitting a list cap."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        clean_slug = normalize_dream_slug(slug, fallback="")
        valid_statuses = [s for s in statuses if s in VALID_TOPIC_STATUSES]
        if not clean_slug or not valid_statuses:
            return None
        b = self.dialect.bind
        marks = ", ".join(b for _ in valid_statuses)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT *
                FROM dream_topic_threads
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND slug = {b} AND status IN ({marks})
                ORDER BY epoch_inserted_seq ASC, topic_id ASC
                LIMIT 1
                """,
                (clean_team, clean_scope, clean_owner, clean_slug, *valid_statuses),
            ).fetchone()
        return _row_to_topic(row) if row is not None else None

    def list_topics(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        statuses: Sequence[str] = ("active", "dormant"),
        include_tainted: bool = True,
        limit: int = 100,
        order_by: Literal["insertion", "recent"] = "insertion",
        include_topic_ids: Sequence[str] = (),
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[DreamTopicRecord]:
        """List an owner's topics ordered by insertion sequence or recent activity.

        When ``include_topic_ids`` is supplied, any matching still-eligible topics from
        that set not already returned by the top-``limit`` query are also fetched so
        pinned Layer-2 topics stay visible even when an owner has >200 active topics.
        """

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        valid_statuses = [s for s in statuses if s in VALID_TOPIC_STATUSES]
        if not valid_statuses:
            return []
        safe_limit = max(1, min(int(limit or 100), 500))
        b = self.dialect.bind
        marks = ", ".join(b for _ in valid_statuses)
        taint_clause = "" if include_tainted else " AND external_content_tainted = 0"
        order_clause = (
            "ORDER BY last_active_at_utc DESC, activation_score DESC, touch_count DESC, epoch_inserted_seq DESC, topic_id ASC"
            if order_by == "recent"
            else "ORDER BY epoch_inserted_seq ASC, topic_id ASC"
        )
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM dream_topic_threads
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND status IN ({marks}){taint_clause}
                {order_clause}
                LIMIT {b}
                """,
                (clean_team, clean_scope, clean_owner, *valid_statuses, safe_limit),
            ).fetchall()
            topics = [_row_to_topic(r) for r in rows]
            if include_topic_ids:
                seen_ids = {t.topic_id for t in topics}
                missing_pinned = sorted(
                    {str(tid or "").strip() for tid in include_topic_ids if str(tid or "").strip()} - seen_ids
                )
                if missing_pinned:
                    pin_marks = ", ".join(b for _ in missing_pinned)
                    extra_rows = conn.execute(
                        f"""
                        SELECT *
                        FROM dream_topic_threads
                        WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                          AND status IN ({marks}){taint_clause}
                          AND topic_id IN ({pin_marks})
                        ORDER BY epoch_inserted_seq ASC, topic_id ASC
                        """,
                        (clean_team, clean_scope, clean_owner, *valid_statuses, *missing_pinned),
                    ).fetchall()
                    topics.extend(_row_to_topic(r) for r in extra_rows)
        return topics

    def get_topic_statuses(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_ids: Sequence[str],
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> dict[str, tuple[str, bool]]:
        """Return ``{topic_id: (status, external_content_tainted)}`` for Layer-2 rebake checks."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        clean_ids = sorted({str(tid or "").strip() for tid in topic_ids if str(tid or "").strip()})
        if not clean_ids:
            return {}
        b = self.dialect.bind
        marks = ", ".join(b for _ in clean_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT topic_id, status, external_content_tainted
                FROM dream_topic_threads
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND topic_id IN ({marks})
                """,
                (clean_team, clean_scope, clean_owner, *clean_ids),
            ).fetchall()
        return {
            str(r["topic_id"]): (str(r["status"]), bool(r["external_content_tainted"]))
            for r in rows
        }

    def update_topic(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: str,
        title: Optional[str] = None,
        slug: Optional[str] = None,
        status: Optional[str] = None,
        summary_text: Optional[str] = None,
        open_loops: Optional[Sequence[str]] = None,
        tags: Optional[Sequence[str]] = None,
        linked_records: Optional[Mapping[str, Any]] = None,
        external_content_tainted: Optional[bool] = None,
        taint_sources: Optional[Sequence[str]] = None,
        activation_score: Optional[float] = None,
        touches_since_synthesis: Optional[int] = None,
        needs_resynthesis: Optional[bool] = None,
        summary_rebuilt_at_utc: Optional[str] = None,
        last_active_at_utc: Optional[str] = None,
        card_embedding: Any = ...,
        card_embedding_scale: Any = ...,
        card_embedding_dim: Any = ...,
        expected_index_version: Optional[tuple[str, int]] = None,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> Optional[DreamTopicRecord]:
        """Update topic metadata derived strictly from stored intact episodes.

        Requires ``expected_index_version=(generation_id, version)`` for any text,
        metadata, or embedding field; every history clean-up of the owner's turns
        (including unconsolidated conversations) bumps ``dream_index_version`` so
        stale writes fail closed.
        """

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        if status is not None and status not in VALID_TOPIC_STATUSES:
            raise ValueError(f"Invalid topic status: {status!r}")
        writes_text_or_derived = (
            title is not None
            or slug is not None
            or summary_text is not None
            or open_loops is not None
            or tags is not None
            or linked_records is not None
            or taint_sources is not None
            or card_embedding is not ...
        )
        if writes_text_or_derived and expected_index_version is None:
            raise ValueError(
                "expected_index_version=(generation_id, version) is required when updating topic text, metadata, or embedding."
            )
        ts = now_utc or utc_now_iso()
        b = self.dialect.bind
        will_maybe_invalidate = bool(external_content_tainted) or status in {"deleted", "merged"}
        with self._connect() as conn:
            conn.begin_write()
            if will_maybe_invalidate:
                lock_conversation_threads_for_snapshot_clear_in_tx(
                    conn, self.dialect, owner_canonical_user_id=clean_owner
                )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            if expected_index_version is not None:
                cur_ver = _current_index_version_tuple_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                )
                if cur_ver != expected_index_version:
                    conn.rollback()
                    raise DreamTopicStateChangedError(
                        f"Expected index version {expected_index_version}, saw {cur_ver}."
                    )
            resolved_id, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=topic_id,
            )
            if not resolved_id:
                conn.commit()
                return None
            cur_row = conn.execute(
                f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}",
                (resolved_id,),
            ).fetchone()
            if cur_row is None:
                conn.commit()
                return None
            existing = _row_to_topic(cur_row)
            new_title = str(title).strip() if title is not None else existing.title
            new_slug = normalize_dream_slug(slug) if slug is not None else existing.slug
            new_status = status if status is not None else existing.status
            new_summary = str(summary_text) if summary_text is not None else existing.summary_text
            new_loops = (
                list(_clean_str_tuple(open_loops, max_items=24))
                if open_loops is not None
                else list(existing.open_loops)
            )
            new_tags = (
                list(_clean_str_tuple(tags, max_items=32))
                if tags is not None
                else list(existing.tags)
            )
            new_linked = (
                _merge_linked_records(existing.linked_records, linked_records)
                if linked_records is not None
                else existing.linked_records
            )
            new_tainted = existing.external_content_tainted or bool(external_content_tainted)
            merged_taint_sources = (
                list(
                    _clean_str_tuple(
                        [*existing.taint_sources, *(taint_sources or ())],
                        max_items=64,
                    )
                )
                if new_tainted
                else []
            )
            new_activation = float(activation_score) if activation_score is not None else existing.activation_score
            new_touches_since = (
                int(touches_since_synthesis)
                if touches_since_synthesis is not None
                else existing.touches_since_synthesis
            )
            new_needs_resynth = (
                bool(needs_resynthesis) if needs_resynthesis is not None else existing.needs_resynthesis
            )
            new_rebuilt_at = (
                summary_rebuilt_at_utc if summary_rebuilt_at_utc is not None else existing.summary_rebuilt_at_utc
            )
            new_last_active = last_active_at_utc or existing.last_active_at_utc
            new_emb = existing.card_embedding if card_embedding is ... else card_embedding
            new_scale = existing.card_embedding_scale if card_embedding_scale is ... else card_embedding_scale
            new_dim = existing.card_embedding_dim if card_embedding_dim is ... else card_embedding_dim

            conn.execute(
                f"""
                UPDATE dream_topic_threads
                SET slug = {b},
                    title = {b},
                    status = {b},
                    summary_text = {b},
                    open_loops_json = {b},
                    tags_json = {b},
                    linked_records_json = {b},
                    external_content_tainted = {b},
                    taint_sources_json = {b},
                    activation_score = {b},
                    touches_since_synthesis = {b},
                    needs_resynthesis = {b},
                    summary_rebuilt_at_utc = {b},
                    last_active_at_utc = {b},
                    card_embedding = {b},
                    card_embedding_scale = {b},
                    card_embedding_dim = {b},
                    updated_at_utc = {b}
                WHERE topic_id = {b}
                """,
                (
                    new_slug,
                    new_title,
                    new_status,
                    new_summary,
                    _json_dumps(new_loops),
                    _json_dumps(new_tags),
                    _json_dumps(new_linked),
                    1 if new_tainted else 0,
                    _json_dumps(merged_taint_sources),
                    new_activation,
                    new_touches_since,
                    1 if new_needs_resynth else 0,
                    new_rebuilt_at,
                    new_last_active,
                    new_emb,
                    float(new_scale) if new_scale is not None else None,
                    int(new_dim) if new_dim is not None else None,
                    ts,
                    resolved_id,
                ),
            )
            _refresh_topic_pretokenized_in_tx(
                conn,
                self.dialect,
                topic_id=resolved_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
            )
            _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )
            newly_tainted = (not existing.external_content_tainted) and new_tainted
            if will_maybe_invalidate and (newly_tainted or new_status in {"deleted", "merged"}):
                reason = "dream_topic_tainted" if newly_tainted else f"dream_topic_{new_status}"
                clear_stored_layer2_snapshots_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    owner_canonical_user_id=clean_owner,
                    reason=reason,
                    threads_already_locked=True,
                )
            updated = conn.execute(
                f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}",
                (resolved_id,),
            ).fetchone()
            conn.commit()
        return _row_to_topic(updated) if updated is not None else None

    def set_topic_sensitivity(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: str,
        sensitivity: str,
        set_by: str,
        now_utc: Optional[str] = None,
    ) -> Optional[DreamTopicRecord]:
        """Mark a person's topic ``sensitive`` or ``ordinary``; None when they have no such topic.

        Raises ``PersonChoseMarkError`` when an agent would change a mark the
        person set, or would call a topic built from outside content ordinary:
        such content could ask for exactly that, so only the person may.
        """

        clean_team, clean_scope, clean_owner = require_personal_scope(team_id, owner_scope_key)
        requested = checked_mark(sensitivity)
        if requested is None:
            raise ValueError("A mark is required.")
        setter = checked_setter(set_by)
        ts = now_utc or utc_now_iso()
        b = self.dialect.bind
        will_maybe_invalidate = requested == SENSITIVE
        with self._connect() as conn:
            conn.begin_write()
            if will_maybe_invalidate:
                lock_conversation_threads_for_snapshot_clear_in_tx(
                    conn, self.dialect, owner_canonical_user_id=clean_owner
                )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            resolved_id, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=topic_id,
            )
            row = (
                conn.execute(f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}", (resolved_id,)).fetchone()
                if resolved_id
                else None
            )
            if row is None:
                conn.commit()
                return None
            topic = _row_to_topic(row)
            if only_the_person_may(topic.sensitivity_mark, requested, set_by=setter):
                conn.rollback()
                raise PersonChoseMarkError(f"Topic {resolved_id}: {mark_refusal(topic.sensitivity_mark)}")
            if requested == ORDINARY and setter != SET_BY_PERSON and topic.external_content_tainted:
                conn.rollback()
                raise PersonChoseMarkError(
                    "This topic contains content from outside, so only the person can say it is fine to mention."
                )
            mark = next_mark(topic.sensitivity_mark, requested, set_by=setter)
            became_sensitive = not shown_as_sensitive(topic.sensitivity) and shown_as_sensitive(mark.value)
            told = topic.sensitivity_told_at_utc if topic.sensitivity == SENSITIVE else None
            conn.execute(
                f"""
                UPDATE dream_topic_threads
                SET sensitivity = {b}, sensitivity_set_by = {b}, sensitivity_told_at_utc = {b}, updated_at_utc = {b}
                WHERE topic_id = {b}
                """,
                (mark.value, mark.set_by, told, ts, resolved_id),
            )
            # The recall ranker caches topics by index version; a new version makes it read the mark.
            _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )
            if became_sensitive:
                clear_stored_layer2_snapshots_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    owner_canonical_user_id=clean_owner,
                    reason="dream_topic_marked_sensitive",
                    threads_already_locked=True,
                )
            updated = conn.execute(f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}", (resolved_id,)).fetchone()
            conn.commit()
        return _row_to_topic(updated)

    def mark_topic_sensitivity_told(self, *, team_id: str, owner_scope_key: str, topic_ids: Sequence[str]) -> int:
        """Record that the person was told an agent marked these topics sensitive."""

        clean_team, clean_scope, clean_owner = require_personal_scope(team_id, owner_scope_key)
        wanted = sorted({str(topic_id) for topic_id in topic_ids if topic_id})
        if not wanted:
            return 0
        b = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            cursor = conn.execute(
                f"""
                UPDATE dream_topic_threads
                SET sensitivity_told_at_utc = {b}
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND sensitivity_told_at_utc IS NULL AND topic_id IN ({', '.join(b for _ in wanted)})
                """,
                (utc_now_iso(), clean_team, clean_scope, clean_owner, *wanted),
            )
            conn.commit()
        return int(cursor.rowcount or 0)

    def _merge_topics_in_tx(
        self,
        conn: Any,
        *,
        team_id: str,
        scope_kind: str,
        owner_scope_key: str,
        source_topic_id: str,
        target_topic_id: str,
        now_ts: str,
    ) -> DreamTopicRecord:
        """Execute topic merge inside an already-open write transaction holding canonical locks."""

        b = self.dialect.bind
        src_id, _ = _resolve_topic_id_in_tx(
            conn,
            self.dialect,
            team_id=team_id,
            scope_kind=scope_kind,
            owner_scope_key=owner_scope_key,
            topic_id=source_topic_id,
        )
        dst_id, _ = _resolve_topic_id_in_tx(
            conn,
            self.dialect,
            team_id=team_id,
            scope_kind=scope_kind,
            owner_scope_key=owner_scope_key,
            topic_id=target_topic_id,
        )
        if not src_id or not dst_id:
            raise KeyError("Both source_topic_id and target_topic_id must exist.")
        if src_id == dst_id:
            raise DreamRedirectCycleError(f"Cannot merge topic {src_id!r} into itself.")

        src = _row_to_topic(
            conn.execute(f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}", (src_id,)).fetchone()
        )
        dst = _row_to_topic(
            conn.execute(f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}", (dst_id,)).fetchone()
        )

        src_ep_row = conn.execute(
            f"SELECT episode_id FROM dream_topic_episodes WHERE topic_id = {b} ORDER BY ended_at_utc DESC, episode_id DESC LIMIT 1",
            (src_id,),
        ).fetchone()
        src_alias_episode_id = str(src_ep_row["episode_id"]) if src_ep_row is not None else None

        conn.execute(
            f"""
            UPDATE dream_topic_threads
            SET merged_into_topic_id = {b}, updated_at_utc = {b}
            WHERE merged_into_topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
            """,
            (dst_id, now_ts, src_id, team_id, scope_kind, owner_scope_key),
        )
        conn.execute(
            f"""
            UPDATE dream_topic_episodes
            SET topic_id = {b}, topic_title = NULL, topic_slug = NULL, updated_at_utc = {b}
            WHERE topic_id = {b}
            """,
            (dst_id, now_ts, src_id),
        )
        src_dec_keys = {
            str(r["decision_key"])
            for r in conn.execute(
                f"SELECT DISTINCT decision_key FROM dream_topic_decisions WHERE topic_id = {b}",
                (src_id,),
            ).fetchall()
        }
        conn.execute(
            f"UPDATE dream_topic_decisions SET topic_id = {b}, updated_at_utc = {b} WHERE topic_id = {b}",
            (dst_id, now_ts, src_id),
        )
        deferred_keys, _rebound, _unmatched_other = _resolve_deferred_decision_links_in_tx(
            conn,
            self.dialect,
            topic_id=dst_id,
            team_id=team_id,
            scope_kind=scope_kind,
            owner_scope_key=owner_scope_key,
            now_ts=now_ts,
        )
        for dkey in sorted(src_dec_keys | deferred_keys):
            _recompute_decision_timeline_in_tx(
                conn,
                self.dialect,
                topic_id=dst_id,
                team_id=team_id,
                scope_kind=scope_kind,
                owner_scope_key=owner_scope_key,
                decision_key=dkey,
                now_ts=now_ts,
            )
        src_cues = conn.execute(
            f"SELECT * FROM dream_topic_cues WHERE topic_id = {b}",
            (src_id,),
        ).fetchall()
        for crow in src_cues:
            exists = conn.execute(
                f"""
                SELECT 1 FROM dream_topic_cues
                WHERE topic_id = {b} AND episode_id = {b}
                  AND source_conversation_id = {b} AND source_turn_index = {b}
                  AND cue_word = {b} AND origin = {b}
                """,
                (
                    dst_id,
                    crow["episode_id"],
                    crow["source_conversation_id"],
                    crow["source_turn_index"],
                    crow["cue_word"],
                    crow["origin"],
                ),
            ).fetchone()
            if exists is None:
                conn.execute(
                    f"UPDATE dream_topic_cues SET topic_id = {b} WHERE cue_id = {b}",
                    (dst_id, crow["cue_id"]),
                )
            else:
                conn.execute(
                    f"DELETE FROM dream_topic_cues WHERE cue_id = {b}",
                    (crow["cue_id"],),
                )
        conn.execute(
            f"UPDATE dream_tag_aliases SET topic_id = {b}, canonical_tag = {b}, updated_at_utc = {b} WHERE topic_id = {b}",
            (dst_id, dst.slug, now_ts, src_id),
        )
        if src.slug and dst.slug and src.slug != dst.slug and src_alias_episode_id:
            conn.execute(
                f"""
                INSERT INTO dream_tag_aliases (
                    team_id, scope_kind, owner_scope_key, alias_tag, canonical_tag,
                    topic_id, episode_id, created_at_utc, updated_at_utc
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                ON CONFLICT (team_id, scope_kind, owner_scope_key, alias_tag) DO UPDATE SET
                    canonical_tag = EXCLUDED.canonical_tag,
                    topic_id = EXCLUDED.topic_id,
                    episode_id = CASE
                        WHEN dream_tag_aliases.topic_id = EXCLUDED.topic_id
                         AND dream_tag_aliases.episode_id IS NOT NULL
                        THEN dream_tag_aliases.episode_id
                        ELSE EXCLUDED.episode_id
                    END,
                    updated_at_utc = EXCLUDED.updated_at_utc
                """,
                (
                    team_id,
                    scope_kind,
                    owner_scope_key,
                    src.slug,
                    dst.slug,
                    dst_id,
                    src_alias_episode_id,
                    now_ts,
                    now_ts,
                ),
            )
        conn.execute(
            f"UPDATE dream_topic_edges SET src_topic_id = {b}, updated_at_utc = {b} WHERE src_topic_id = {b} AND dst_topic_id != {b}",
            (dst_id, now_ts, src_id, dst_id),
        )
        conn.execute(
            f"UPDATE dream_topic_edges SET dst_topic_id = {b}, updated_at_utc = {b} WHERE dst_topic_id = {b} AND src_topic_id != {b}",
            (dst_id, now_ts, src_id, dst_id),
        )
        conn.execute(
            f"DELETE FROM dream_topic_edges WHERE src_topic_id = {b} OR dst_topic_id = {b}",
            (src_id, src_id),
        )
        merged_tainted = dst.external_content_tainted or src.external_content_tainted
        merged_sources = (
            list(_clean_str_tuple([*dst.taint_sources, *src.taint_sources], max_items=64))
            if merged_tainted
            else []
        )
        merged_tags = list(_clean_str_tuple([*dst.tags, *src.tags], max_items=32))
        merged_loops = list(_clean_str_tuple([*dst.open_loops, *src.open_loops], max_items=24))
        merged_linked = _merge_linked_records(dst.linked_records, src.linked_records)
        merged_sensitivity = merged_mark(dst.sensitivity_mark, src.sensitivity_mark)
        # Told already only when the topic whose mark stays was told about.
        merged_told = next(
            (t.sensitivity_told_at_utc for t in (dst, src) if t.sensitivity_mark == merged_sensitivity), None
        )
        first_seen = min(dst.first_seen_at_utc, src.first_seen_at_utc)
        last_active = max(dst.last_active_at_utc, src.last_active_at_utc)

        conn.execute(
            f"""
            UPDATE dream_topic_threads
            SET status = 'merged',
                merged_into_topic_id = {b},
                slug = '',
                title = '',
                summary_text = '',
                open_loops_json = '[]',
                tags_json = '[]',
                linked_records_json = '{{}}',
                external_content_tainted = 0,
                taint_sources_json = '[]',
                pretokenized_text = '',
                card_embedding = NULL,
                card_embedding_scale = NULL,
                card_embedding_dim = NULL,
                sensitivity = NULL,
                sensitivity_set_by = NULL,
                sensitivity_told_at_utc = NULL,
                updated_at_utc = {b}
            WHERE topic_id = {b}
            """,
            (dst_id, now_ts, src_id),
        )
        conn.execute(
            f"""
            UPDATE dream_topic_threads
            SET open_loops_json = {b},
                tags_json = {b},
                linked_records_json = {b},
                external_content_tainted = {b},
                taint_sources_json = {b},
                touch_count = {b},
                needs_resynthesis = 1,
                sensitivity = {b},
                sensitivity_set_by = {b},
                sensitivity_told_at_utc = {b},
                first_seen_at_utc = {b},
                last_active_at_utc = {b},
                updated_at_utc = {b}
            WHERE topic_id = {b}
            """,
            (
                _json_dumps(merged_loops),
                _json_dumps(merged_tags),
                _json_dumps(merged_linked),
                1 if merged_tainted else 0,
                _json_dumps(merged_sources),
                dst.touch_count + src.touch_count,
                merged_sensitivity.value,
                merged_sensitivity.set_by,
                merged_told,
                first_seen,
                last_active,
                now_ts,
                dst_id,
            ),
        )
        _refresh_topic_pretokenized_in_tx(
            conn,
            self.dialect,
            topic_id=dst_id,
            team_id=team_id,
            scope_kind=scope_kind,
            owner_scope_key=owner_scope_key,
        )
        out_row = conn.execute(
            f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}",
            (dst_id,),
        ).fetchone()
        return _row_to_topic(out_row)

    def merge_topics(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        source_topic_id: str,
        target_topic_id: str,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> DreamTopicRecord:
        """Merge ``source_topic_id`` into ``target_topic_id``, reducing source to a blank redirect stub."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        ts = now_utc or utc_now_iso()
        with self._connect() as conn:
            conn.begin_write()
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn, self.dialect, owner_canonical_user_id=clean_owner
            )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            merged = self._merge_topics_in_tx(
                conn,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                source_topic_id=source_topic_id,
                target_topic_id=target_topic_id,
                now_ts=ts,
            )
            _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )
            clear_stored_layer2_snapshots_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                owner_canonical_user_id=clean_owner,
                reason="dream_topic_merged",
                threads_already_locked=True,
            )
            conn.commit()
        return merged

    def delete_topic(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: str,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> bool:
        """Resolve redirects and permanently delete the canonical topic, all redirects, and dependent rows."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        ts = now_utc or utc_now_iso()
        b = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn, self.dialect, owner_canonical_user_id=clean_owner
            )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            resolved_id, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=topic_id,
            )
            if not resolved_id:
                conn.commit()
                return False
            conn.execute(
                f"DELETE FROM dream_topic_cues WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (resolved_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"DELETE FROM dream_topic_decisions WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (resolved_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"DELETE FROM dream_topic_episodes WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (resolved_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"DELETE FROM dream_tag_aliases WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (resolved_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"""
                DELETE FROM dream_topic_edges
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND (src_topic_id = {b} OR dst_topic_id = {b})
                """,
                (clean_team, clean_scope, clean_owner, resolved_id, resolved_id),
            )
            conn.execute(
                f"""
                DELETE FROM dream_topic_threads
                WHERE merged_into_topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (resolved_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"DELETE FROM dream_topic_threads WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (resolved_id, clean_team, clean_scope, clean_owner),
            )
            _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )
            clear_stored_layer2_snapshots_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                owner_canonical_user_id=clean_owner,
                reason="dream_topic_deleted",
                threads_already_locked=True,
            )
            conn.commit()
        return True

    # -- Episodes, Bi-Temporal Decisions, Cues, Edges, Aliases --------------------------

    def _apply_decision_mutations_in_tx(
        self,
        conn: Any,
        *,
        topic_id: str,
        episode_id: Optional[str],
        team_id: str,
        scope_kind: str,
        owner_scope_key: str,
        decisions: Sequence[DreamDecisionMutation],
        turn_timestamps: Mapping[tuple[str, int], str],
        now_ts: str,
    ) -> tuple[list[str], bool, tuple[str, ...]]:
        """Insert one statement row per assert/retract mutation and replay affected timelines."""

        b = self.dialect.bind
        written_ids: list[str] = []
        new_retraction_meta: dict[str, tuple[str, Optional[str]]] = {}
        touched_keys: set[str] = set()

        for item in decisions:
            action = str(item.action or "active").strip().lower()
            raw_key = str(item.decision_key or "").strip()
            d_key = raw_key if raw_key in PENDING_DECISION_KEYS else normalize_dream_slug(raw_key, fallback="decision")
            d_text = str(item.decision_text or "").strip()
            src_conv = str(item.source_conversation_id or "").strip()
            src_turn = int(item.source_turn_index or 0)
            if not src_conv or src_turn <= 0:
                raise ValueError("Decision mutation requires non-empty source_conversation_id and source_turn_index > 0.")
            explicit_vf = str(item.valid_from_utc or "").strip()
            valid_from = explicit_vf or str(turn_timestamps.get((src_conv, src_turn), "") or "").strip()
            if not valid_from:
                raise ValueError(
                    f"Decision valid_from_utc could not be resolved from turn ({src_conv!r}, {src_turn})."
                )
            if item.statement_order is None:
                ord_row = conn.execute(
                    f"""
                    SELECT COALESCE(MAX(statement_order), -1)
                    FROM dream_topic_decisions
                    WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                      AND source_conversation_id = {b} AND source_turn_index = {b}
                    """,
                    (topic_id, team_id, scope_kind, owner_scope_key, src_conv, src_turn),
                ).fetchone()
                stmt_order = int(ord_row[0]) + 1 if ord_row is not None else 0
            else:
                stmt_order = int(item.statement_order)
            d_tainted = bool(item.external_content_tainted)
            d_sources = list(_clean_str_tuple(item.taint_sources, max_items=32)) if d_tainted else []

            if action == "retract":
                stmt_kind = "retract"
                reason_text = str(item.retraction_reason or d_text or "retracted").strip()
                stored_text = d_text or reason_text
                target_sha256 = (
                    str(item.target_decision_sha256 or "").strip()
                    or _decision_text_sha256(item.target_decision_text)
                )
                # Never copy another turn's raw decision prose into target_decision_text so deleting
                # that earlier turn leaves zero trace of its text on surviving retraction rows.
                target_text = None
                deferred_frag = str(item.deferred_target_fragment or "").strip() or None
                own_key = (
                    normalize_dream_slug(item.own_decision_key, fallback="")
                    if item.own_decision_key
                    else normalize_dream_slug(deferred_frag or stored_text, fallback="retract")[:48]
                )
            else:
                if not d_text:
                    continue
                stmt_kind = "assert"
                reason_text = None
                stored_text = d_text
                target_text = None
                target_sha256 = None
                deferred_frag = str(item.deferred_target_fragment or "").strip() or None
                own_key = (
                    normalize_dream_slug(item.own_decision_key, fallback="")
                    if item.own_decision_key
                    else d_key
                )

            new_dec_id = new_id("ddec")
            allow_cross_int = 1 if (deferred_frag and bool(item.allow_cross_topic_rebind)) else 0
            conn.execute(
                f"""
                INSERT INTO dream_topic_decisions (
                    decision_id, topic_id, episode_id, team_id, scope_kind, owner_scope_key,
                    source_conversation_id, source_turn_index, statement_kind, statement_order,
                    decision_key, decision_text, status, superseded_by_decision_id,
                    retracted_by_decision_id, target_decision_text, target_decision_sha256,
                    deferred_target_fragment, own_decision_key, allow_cross_topic_rebind,
                    retraction_reason, external_content_tainted, taint_sources_json,
                    valid_from_utc, valid_until_utc, recorded_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, 'active', NULL,
                    NULL, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, NULL, {b}, {b}
                )
                """,
                (
                    new_dec_id,
                    topic_id,
                    episode_id,
                    team_id,
                    scope_kind,
                    owner_scope_key,
                    src_conv,
                    src_turn,
                    stmt_kind,
                    stmt_order,
                    d_key,
                    stored_text,
                    target_text,
                    target_sha256,
                    deferred_frag,
                    own_key,
                    allow_cross_int,
                    reason_text,
                    1 if d_tainted else 0,
                    _json_dumps(d_sources),
                    valid_from,
                    now_ts,
                    now_ts,
                ),
            )
            written_ids.append(new_dec_id)
            if stmt_kind == "retract":
                new_retraction_meta[new_dec_id] = (d_key, target_sha256 or deferred_frag)
            touched_keys.add(d_key)

        extra_deferred_keys, rebound_retractions, unmatched_other_rebounds = _resolve_deferred_decision_links_in_tx(
            conn,
            self.dialect,
            topic_id=topic_id,
            team_id=team_id,
            scope_kind=scope_kind,
            owner_scope_key=owner_scope_key,
            now_ts=now_ts,
        )
        touched_keys.update(extra_deferred_keys)
        new_retraction_topics: dict[str, str] = {rid: topic_id for rid in new_retraction_meta}
        for rid, (rebound_tid, rebound_key) in rebound_retractions.items():
            if rid in new_retraction_meta:
                _old_k, target_marker = new_retraction_meta[rid]
                new_retraction_meta[rid] = (rebound_key, target_marker)
                new_retraction_topics[rid] = rebound_tid

        unmatched_new: list[str] = []
        had_rebound_effective_retraction = any(
            rebound_tid != topic_id and rid not in unmatched_other_rebounds
            for rid, (rebound_tid, _rebound_key) in rebound_retractions.items()
        )
        for rid, (rk, target_marker) in new_retraction_meta.items():
            if new_retraction_topics.get(rid) != topic_id and rid in unmatched_other_rebounds:
                unmatched_new.append(rid)
                self._logger.warning(
                    "event=dream_retraction_unmatched topic_id=%s retraction_id=%s has_target=%s",
                    new_retraction_topics[rid],
                    rid,
                    bool(target_marker),
                )
        for dkey in sorted(touched_keys):
            unmatched_in_key = set(
                _recompute_decision_timeline_in_tx(
                    conn,
                    self.dialect,
                    topic_id=topic_id,
                    team_id=team_id,
                    scope_kind=scope_kind,
                    owner_scope_key=owner_scope_key,
                    decision_key=dkey,
                    now_ts=now_ts,
                )
            )
            for rid, (rtid, rkey) in rebound_retractions.items():
                if rtid == topic_id and rkey == dkey and rid not in unmatched_in_key:
                    had_rebound_effective_retraction = True
            for rid, (rk, target_marker) in new_retraction_meta.items():
                if new_retraction_topics.get(rid) == topic_id and rk == dkey and rid in unmatched_in_key:
                    unmatched_new.append(rid)
                    self._logger.warning(
                        "event=dream_retraction_unmatched topic_id=%s retraction_id=%s has_target=%s",
                        topic_id,
                        rid,
                        bool(target_marker),
                    )

        unmatched_set = set(unmatched_new)
        had_effective_retraction = (
            any(rid not in unmatched_set for rid in new_retraction_meta)
            or had_rebound_effective_retraction
        )
        return written_ids, had_effective_retraction, tuple(unmatched_new)

    def _insert_cues_in_tx(
        self,
        conn: Any,
        *,
        topic_id: str,
        episode_id: str,
        team_id: str,
        scope_kind: str,
        owner_scope_key: str,
        cues: Sequence[DreamCueInput],
        now_ts: str,
    ) -> int:
        b = self.dialect.bind
        inserted = 0
        for cue in cues:
            word = str(cue.cue_word or "").strip().casefold()
            if not word or " " in word:
                continue
            origin = str(cue.origin or "dream").strip().lower()
            if origin not in VALID_CUE_ORIGINS:
                raise ValueError(f"Invalid cue origin: {origin!r}")
            src_conv = str(cue.source_conversation_id or "").strip()
            src_turn = int(cue.source_turn_index or 0)
            if not src_conv or src_turn <= 0:
                raise ValueError("Cue requires non-empty source_conversation_id and source_turn_index > 0.")
            exists = conn.execute(
                f"""
                SELECT 1 FROM dream_topic_cues
                WHERE topic_id = {b} AND episode_id = {b}
                  AND source_conversation_id = {b} AND source_turn_index = {b}
                  AND cue_word = {b} AND origin = {b}
                """,
                (topic_id, episode_id, src_conv, src_turn, word, origin),
            ).fetchone()
            if exists is not None:
                continue
            conn.execute(
                f"""
                INSERT INTO dream_topic_cues (
                    cue_id, topic_id, episode_id, team_id, scope_kind, owner_scope_key,
                    source_conversation_id, source_turn_index, cue_word, origin, weight, created_at_utc
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                """,
                (
                    new_id("dcue"),
                    topic_id,
                    episode_id,
                    team_id,
                    scope_kind,
                    owner_scope_key,
                    src_conv,
                    src_turn,
                    word,
                    origin,
                    float(cue.weight or 1.0),
                    now_ts,
                ),
            )
            inserted += 1
        return inserted

    def commit_episode_with_turn_guards(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        conversation_id: str,
        turn_indices: Sequence[int],
        topic_id: Optional[str],
        create_title: Optional[str] = None,
        create_slug: Optional[str] = None,
        episode_title: str = "",
        episode_summary: str = "",
        open_loops: Sequence[str] = (),
        tags: Sequence[str] = (),
        citations: Optional[Mapping[str, Any]] = None,
        linked_records: Optional[Mapping[str, Any]] = None,
        external_content_tainted: bool = False,
        taint_sources: Sequence[str] = (),
        decisions: Sequence[DreamDecisionMutation] = (),
        cues: Sequence[DreamCueInput] = (),
        aliases: Sequence[tuple[str, str]] = (),
        post_commit_merges: Sequence[tuple[str, str]] = (),
        started_at_utc: Optional[str] = None,
        ended_at_utc: Optional[str] = None,
        rebuilt_summary_text: Optional[str] = None,
        card_embedding: Any = ...,
        card_embedding_scale: Any = ...,
        card_embedding_dim: Any = ...,
        expected_index_version: Optional[tuple[str, int]] = None,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> DreamEpisodeCommitResult:
        """Atomically verify source turns and version guard, attach episode, apply decisions/cues, and mark turns."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        clean_conv = str(conversation_id or "").strip()
        clean_turns = sorted({int(idx) for idx in turn_indices if int(idx) > 0})
        if not clean_conv or not clean_turns:
            return DreamEpisodeCommitResult(committed=False, reason="invalid_source_turns")
        if (rebuilt_summary_text is not None or card_embedding is not ...) and expected_index_version is None:
            raise ValueError(
                "expected_index_version=(generation_id, version) is required when committing a pre-built summary or embedding."
            )

        extra_source_turns: list[tuple[str, int]] = []
        for dec in decisions:
            if not str(dec.source_conversation_id or "").strip() or int(dec.source_turn_index or 0) <= 0:
                raise ValueError(
                    "Every DreamDecisionMutation requires non-empty source_conversation_id and source_turn_index > 0."
                )
            extra_source_turns.append((str(dec.source_conversation_id).strip(), int(dec.source_turn_index)))
        for cue in cues:
            if not str(cue.source_conversation_id or "").strip() or int(cue.source_turn_index or 0) <= 0:
                raise ValueError(
                    "Every DreamCueInput requires non-empty source_conversation_id and source_turn_index > 0."
                )
            extra_source_turns.append((str(cue.source_conversation_id).strip(), int(cue.source_turn_index)))

        all_conv_ids = sorted({clean_conv, *(cid for cid, _ in extra_source_turns)})
        ts = now_utc or utc_now_iso()
        ep_start = started_at_utc or ts
        ep_end = ended_at_utc or ts
        episode_id = new_id("dep")
        clean_tags = _clean_str_tuple(tags, max_items=32)
        clean_loops = _clean_str_tuple(open_loops, max_items=24)
        clean_taint_sources = _clean_str_tuple(taint_sources, max_items=64) if external_content_tainted else ()
        clean_citations = dict(citations or {})
        clean_linked = _merge_linked_records(
            _normalize_linked_records(linked_records),
            {"conversation_ids": [clean_conv]},
        )
        b = self.dialect.bind

        with self._connect() as conn:
            conn.begin_write()
            ensure_dream_turn_columns_in_tx(conn, self.dialect, logger=self._logger)
            if post_commit_merges:
                lock_conversation_threads_for_snapshot_clear_in_tx(
                    conn, self.dialect, owner_canonical_user_id=clean_owner
                )
            else:
                lock_conversation_threads_for_snapshot_clear_in_tx(
                    conn,
                    self.dialect,
                    conversation_ids=all_conv_ids,
                    owner_canonical_user_id=clean_owner,
                    match_any_scope=True,
                )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)

            if expected_index_version is not None:
                cur_ver = _current_index_version_tuple_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                )
                if cur_ver != expected_index_version:
                    conn.rollback()
                    return DreamEpisodeCommitResult(committed=False, reason="topic_state_changed")

            resolved_topic_id: Optional[str] = None
            existing_topic: Optional[DreamTopicRecord] = None
            if topic_id is not None and str(topic_id).strip():
                resolved_topic_id, _ = _resolve_topic_id_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                    topic_id=str(topic_id).strip(),
                )
                if not resolved_topic_id:
                    conn.rollback()
                    return DreamEpisodeCommitResult(committed=False, reason="topic_not_found")
                trow = conn.execute(
                    f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}",
                    (resolved_topic_id,),
                ).fetchone()
                if trow is None or str(trow["status"]) not in {"active", "dormant"}:
                    conn.rollback()
                    return DreamEpisodeCommitResult(committed=False, reason="topic_not_found")
                existing_topic = _row_to_topic(trow)
            else:
                raw_slug_source = str(create_slug or create_title or episode_title or "").strip()
                precomputed_slug = normalize_dream_slug(raw_slug_source) if raw_slug_source else ""
                if precomputed_slug:
                    slug_row = conn.execute(
                        f"""
                        SELECT *
                        FROM dream_topic_threads
                        WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                          AND slug = {b} AND status IN ('active', 'dormant')
                        ORDER BY epoch_inserted_seq ASC, topic_id ASC
                        LIMIT 1
                        """,
                        (clean_team, clean_scope, clean_owner, precomputed_slug),
                    ).fetchone()
                    if slug_row is not None:
                        if expected_index_version is not None and rebuilt_summary_text is not None:
                            conn.rollback()
                            return DreamEpisodeCommitResult(committed=False, reason="topic_state_changed")
                        existing_topic = _row_to_topic(slug_row)
                        resolved_topic_id = existing_topic.topic_id

            all_source_turns = list({*((clean_conv, idx) for idx in clean_turns), *extra_source_turns})
            ext_ok, ext_reason, turn_timestamps = resolve_verified_turn_timestamps_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                owner_canonical_user_id=clean_owner,
                source_turns=all_source_turns,
            )
            if not ext_ok:
                conn.rollback()
                return DreamEpisodeCommitResult(committed=False, reason=ext_reason)

            ep_turn_ts = [
                turn_timestamps[(clean_conv, idx)]
                for idx in clean_turns
                if turn_timestamps.get((clean_conv, idx))
            ]
            if not started_at_utc and ep_turn_ts:
                ep_start = min(ep_turn_ts)
            if not ended_at_utc and ep_turn_ts:
                ep_end = max(ep_turn_ts)

            ok, reason = verify_and_mark_turns_dream_consolidated_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                owner_canonical_user_id=clean_owner,
                conversation_id=clean_conv,
                turn_indices=clean_turns,
                episode_id=episode_id,
                consolidated_at_utc=ts,
            )
            if not ok:
                conn.rollback()
                return DreamEpisodeCommitResult(committed=False, reason=reason)

            episode_origin_title: Optional[str] = None
            episode_origin_slug: Optional[str] = None
            if existing_topic is None:
                resolved_topic_id = new_id("dtopic")
                init_title = str(create_title or episode_title or "").strip() or f"Topic {resolved_topic_id[-8:]}"
                init_slug = normalize_dream_slug(create_slug or init_title)
                episode_origin_title = init_title
                episode_origin_slug = init_slug
                seq = _next_epoch_inserted_seq_in_tx(
                    conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner
                )
                init_summary = str(rebuilt_summary_text if rebuilt_summary_text is not None else episode_summary or "")
                conn.execute(
                    f"""
                    INSERT INTO dream_topic_threads (
                        topic_id, team_id, scope_kind, owner_scope_key, slug, title, status,
                        summary_text, open_loops_json, tags_json, linked_records_json,
                        external_content_tainted, taint_sources_json, merged_into_topic_id,
                        activation_score, touch_count, touches_since_synthesis, needs_resynthesis,
                        summary_rebuilt_at_utc, first_seen_at_utc, last_active_at_utc,
                        epoch_inserted_seq, pretokenized_text,
                        card_embedding, card_embedding_scale, card_embedding_dim,
                        created_at_utc, updated_at_utc
                    ) VALUES (
                        {b}, {b}, {b}, {b}, {b}, {b}, 'active',
                        {b}, {b}, {b}, {b},
                        {b}, {b}, NULL,
                        1.0, 1, {b}, {b},
                        {b}, {b}, {b},
                        {b}, '',
                        {b}, {b}, {b},
                        {b}, {b}
                    )
                    """,
                    (
                        resolved_topic_id,
                        clean_team,
                        clean_scope,
                        clean_owner,
                        init_slug,
                        init_title,
                        init_summary,
                        _json_dumps(list(clean_loops)),
                        _json_dumps(list(clean_tags)),
                        _json_dumps(clean_linked),
                        1 if external_content_tainted else 0,
                        _json_dumps(list(clean_taint_sources)),
                        0 if rebuilt_summary_text is not None else 1,
                        0 if (rebuilt_summary_text is not None or init_summary) else 1,
                        ts if init_summary else None,
                        ep_start,
                        ep_end,
                        seq,
                        None if card_embedding is ... else card_embedding,
                        None
                        if (card_embedding_scale is ... or card_embedding_scale is None)
                        else float(card_embedding_scale),
                        None
                        if (card_embedding_dim is ... or card_embedding_dim is None)
                        else int(card_embedding_dim),
                        ts,
                        ts,
                    ),
                )
                prior_tainted = False
            else:
                resolved_topic_id = existing_topic.topic_id
                prior_tainted = existing_topic.external_content_tainted

            conn.execute(
                f"""
                INSERT INTO dream_topic_episodes (
                    episode_id, topic_id, team_id, scope_kind, owner_scope_key,
                    conversation_id, turn_indices_json, episode_title, episode_summary,
                    topic_title, topic_slug,
                    open_loops_json, tags_json, citations_json,
                    external_content_tainted, taint_sources_json,
                    started_at_utc, ended_at_utc, created_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b}, {b}
                )
                """,
                (
                    episode_id,
                    resolved_topic_id,
                    clean_team,
                    clean_scope,
                    clean_owner,
                    clean_conv,
                    _json_dumps(clean_turns),
                    str(episode_title or create_title or "").strip(),
                    str(episode_summary or ""),
                    episode_origin_title,
                    episode_origin_slug,
                    _json_dumps(list(clean_loops)),
                    _json_dumps(list(clean_tags)),
                    _json_dumps(clean_citations),
                    1 if external_content_tainted else 0,
                    _json_dumps(list(clean_taint_sources)),
                    ep_start,
                    ep_end,
                    ts,
                    ts,
                ),
            )

            decision_ids, had_retraction, unmatched_retraction_ids = self._apply_decision_mutations_in_tx(
                conn,
                topic_id=resolved_topic_id,
                episode_id=episode_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                decisions=decisions,
                turn_timestamps=turn_timestamps,
                now_ts=ts,
            )

            cue_count = 0
            if cues and not external_content_tainted:
                cue_count = self._insert_cues_in_tx(
                    conn,
                    topic_id=resolved_topic_id,
                    episode_id=episode_id,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                    cues=cues,
                    now_ts=ts,
                )

            for raw_alias, raw_canon in aliases:
                a_norm = normalize_dream_slug(raw_alias, fallback="")
                c_norm = normalize_dream_slug(raw_canon, fallback="")
                if not a_norm or not c_norm:
                    continue
                conn.execute(
                    f"""
                    INSERT INTO dream_tag_aliases (
                        team_id, scope_kind, owner_scope_key, alias_tag, canonical_tag,
                        topic_id, episode_id, created_at_utc, updated_at_utc
                    ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                    ON CONFLICT (team_id, scope_kind, owner_scope_key, alias_tag) DO UPDATE SET
                        canonical_tag = EXCLUDED.canonical_tag,
                        topic_id = EXCLUDED.topic_id,
                        episode_id = CASE
                            WHEN dream_tag_aliases.topic_id = EXCLUDED.topic_id
                             AND dream_tag_aliases.episode_id IS NOT NULL
                            THEN dream_tag_aliases.episode_id
                            ELSE EXCLUDED.episode_id
                        END,
                        updated_at_utc = EXCLUDED.updated_at_utc
                    """,
                    (clean_team, clean_scope, clean_owner, a_norm, c_norm, resolved_topic_id, episode_id, ts, ts),
                )

            final_tainted = (
                prior_tainted
                or external_content_tainted
                or any(d.external_content_tainted for d in decisions)
            )
            newly_sensitive = False
            if existing_topic is not None:
                merged_loops = list(_clean_str_tuple([*existing_topic.open_loops, *clean_loops], max_items=24, keep_newest=True))
                merged_tags = list(_clean_str_tuple([*existing_topic.tags, *clean_tags], max_items=32, keep_newest=True))
                merged_linked = _merge_linked_records(existing_topic.linked_records, clean_linked)
                merged_taint = (
                    list(
                        _clean_str_tuple(
                            [
                                *existing_topic.taint_sources,
                                *clean_taint_sources,
                                *(s for d in decisions for s in d.taint_sources),
                            ],
                            max_items=64,
                            keep_newest=True,
                        )
                    )
                    if final_tainted
                    else []
                )
                open_loops_changed = tuple(merged_loops) != existing_topic.open_loops
                decision_changed = bool(decision_ids) or had_retraction
                next_touches = existing_topic.touches_since_synthesis + 1
                next_needs_resynth = (
                    existing_topic.needs_resynthesis
                    or decision_changed
                    or open_loops_changed
                    or not existing_topic.summary_text.strip()
                )
                new_summary = (
                    str(rebuilt_summary_text)
                    if rebuilt_summary_text is not None
                    else existing_topic.summary_text
                )
                if rebuilt_summary_text is not None:
                    next_touches = 0
                    next_needs_resynth = False
                # An agent's "ordinary" was about the topic without this episode: review it again.
                # The person's own choice is about the topic, so it stands.
                kept_mark = existing_topic.sensitivity_mark
                if kept_mark == SensitivityMark(ORDINARY, SET_BY_AGENT):
                    kept_mark = UNREVIEWED
                newly_sensitive = not shown_as_sensitive(existing_topic.sensitivity) and shown_as_sensitive(kept_mark.value)
                new_emb = existing_topic.card_embedding if card_embedding is ... else card_embedding
                new_scale = existing_topic.card_embedding_scale if card_embedding_scale is ... else card_embedding_scale
                new_dim = existing_topic.card_embedding_dim if card_embedding_dim is ... else card_embedding_dim
                conn.execute(
                    f"""
                    UPDATE dream_topic_threads
                    SET status = 'active',
                        summary_text = {b},
                        open_loops_json = {b},
                        tags_json = {b},
                        linked_records_json = {b},
                        external_content_tainted = {b},
                        taint_sources_json = {b},
                        touch_count = {b},
                        touches_since_synthesis = {b},
                        needs_resynthesis = {b},
                        summary_rebuilt_at_utc = {b},
                        first_seen_at_utc = {b},
                        last_active_at_utc = {b},
                        card_embedding = {b},
                        card_embedding_scale = {b},
                        card_embedding_dim = {b},
                        sensitivity = {b},
                        sensitivity_set_by = {b},
                        updated_at_utc = {b}
                    WHERE topic_id = {b}
                    """,
                    (
                        new_summary,
                        _json_dumps(merged_loops),
                        _json_dumps(merged_tags),
                        _json_dumps(merged_linked),
                        1 if final_tainted else 0,
                        _json_dumps(merged_taint),
                        existing_topic.touch_count + 1,
                        next_touches,
                        1 if next_needs_resynth else 0,
                        ts if rebuilt_summary_text is not None else existing_topic.summary_rebuilt_at_utc,
                        min(existing_topic.first_seen_at_utc, ep_start),
                        max(existing_topic.last_active_at_utc, ep_end),
                        new_emb,
                        float(new_scale) if new_scale is not None else None,
                        int(new_dim) if new_dim is not None else None,
                        kept_mark.value,
                        kept_mark.set_by,
                        ts,
                        resolved_topic_id,
                    ),
                )
            elif final_tainted and not external_content_tainted:
                merged_taint = list(
                    _clean_str_tuple([s for d in decisions for s in d.taint_sources], max_items=64)
                )
                conn.execute(
                    f"""
                    UPDATE dream_topic_threads
                    SET external_content_tainted = 1,
                        taint_sources_json = {b},
                        updated_at_utc = {b}
                    WHERE topic_id = {b}
                    """,
                    (_json_dumps(merged_taint), ts, resolved_topic_id),
                )

            _refresh_topic_pretokenized_in_tx(
                conn,
                self.dialect,
                topic_id=resolved_topic_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
            )

            merged_count = 0
            for raw_src_slug, raw_dst_slug in post_commit_merges:
                s_slug = normalize_dream_slug(raw_src_slug, fallback="")
                d_slug = normalize_dream_slug(raw_dst_slug, fallback="")
                if not s_slug or not d_slug or s_slug == d_slug:
                    continue

                def _resolve_slug_in_tx(slug_val: str) -> Optional[str]:
                    row = conn.execute(
                        f"""
                        SELECT topic_id FROM dream_topic_threads
                        WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                          AND slug = {b} AND status IN ('active', 'dormant')
                        LIMIT 1
                        """,
                        (clean_team, clean_scope, clean_owner, slug_val),
                    ).fetchone()
                    if row is not None:
                        return str(row["topic_id"])
                    arow = conn.execute(
                        f"""
                        SELECT topic_id FROM dream_tag_aliases
                        WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                          AND alias_tag = {b} AND topic_id IS NOT NULL
                        LIMIT 1
                        """,
                        (clean_team, clean_scope, clean_owner, slug_val),
                    ).fetchone()
                    if arow is not None and arow["topic_id"]:
                        res_id, _ = _resolve_topic_id_in_tx(
                            conn,
                            self.dialect,
                            team_id=clean_team,
                            scope_kind=clean_scope,
                            owner_scope_key=clean_owner,
                            topic_id=str(arow["topic_id"]),
                        )
                        if res_id:
                            return res_id
                    return None

                m_src_id = _resolve_slug_in_tx(s_slug)
                m_dst_id = _resolve_slug_in_tx(d_slug)
                if not m_src_id or not m_dst_id or m_src_id == m_dst_id:
                    self._logger.info(
                        "event=dream_topic_merge_target_not_found team_id=%s conversation_id=%s",
                        clean_team,
                        clean_conv,
                    )
                    continue
                self._merge_topics_in_tx(
                    conn,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                    source_topic_id=m_src_id,
                    target_topic_id=m_dst_id,
                    now_ts=ts,
                )
                if resolved_topic_id == m_src_id:
                    resolved_topic_id = m_dst_id
                merged_count += 1

            ver = _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )

            newly_tainted = (not prior_tainted) and final_tainted and (existing_topic is not None)
            layer2_invalidated = False
            if had_retraction or newly_tainted or merged_count > 0 or newly_sensitive:
                reason_str = (
                    "dream_topic_merged"
                    if merged_count > 0
                    else (
                        "dream_decision_retracted"
                        if had_retraction
                        else ("dream_topic_tainted" if newly_tainted else "dream_topic_marked_sensitive")
                    )
                )
                clear_stored_layer2_snapshots_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    owner_canonical_user_id=clean_owner,
                    reason=reason_str,
                    threads_already_locked=True,
                )
                layer2_invalidated = True
            conn.commit()
        return DreamEpisodeCommitResult(
            committed=True,
            reason="ok",
            topic_id=resolved_topic_id,
            episode_id=episode_id,
            decision_ids=tuple(decision_ids),
            unmatched_retraction_ids=unmatched_retraction_ids,
            cue_count=cue_count,
            merged_count=merged_count,
            layer2_invalidated=layer2_invalidated,
            index_version=ver,
        )

    def mark_turns_dream_skipped_with_guards(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        conversation_id: str,
        turn_indices: Sequence[int],
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> tuple[bool, str]:
        """Atomically verify and mark ephemeral chatter turns as processed without creating an episode."""

        clean_team, _clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        clean_conv = str(conversation_id or "").strip()
        clean_turns = sorted({int(idx) for idx in turn_indices if int(idx) > 0})
        if not clean_conv or not clean_turns:
            return False, "invalid_source_turns"
        ts = now_utc or utc_now_iso()
        with self._connect() as conn:
            conn.begin_write()
            ensure_dream_turn_columns_in_tx(conn, self.dialect, logger=self._logger)
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn,
                self.dialect,
                conversation_ids=[clean_conv],
                owner_canonical_user_id=clean_owner,
                match_any_scope=True,
            )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            ok, reason = verify_and_mark_turns_dream_consolidated_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                owner_canonical_user_id=clean_owner,
                conversation_id=clean_conv,
                turn_indices=clean_turns,
                episode_id=None,
                consolidated_at_utc=ts,
            )
            if not ok:
                conn.rollback()
                return False, reason
            conn.commit()
        return True, "ok"

    def get_episode(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        episode_id: str,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> Optional[DreamEpisodeRecord]:
        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        b = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM dream_topic_episodes
                WHERE episode_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (episode_id, clean_team, clean_scope, clean_owner),
            ).fetchone()
        return _row_to_episode(row) if row is not None else None

    def list_episodes(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        limit: int = 100,
        order_by: Literal["oldest", "newest"] = "oldest",
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[DreamEpisodeRecord]:
        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        b = self.dialect.bind
        clauses = [f"team_id = {b}", f"scope_kind = {b}", f"owner_scope_key = {b}"]
        params: list[Any] = [clean_team, clean_scope, clean_owner]
        if topic_id:
            clauses.append(f"topic_id = {b}")
            params.append(str(topic_id).strip())
        if conversation_id:
            clauses.append(f"conversation_id = {b}")
            params.append(str(conversation_id).strip())
        safe_limit = max(1, min(int(limit or 100), 500))
        order_sql = (
            "ORDER BY ended_at_utc DESC, created_at_utc DESC, episode_id DESC"
            if order_by == "newest"
            else "ORDER BY ended_at_utc ASC, episode_id ASC"
        )
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM dream_topic_episodes
                WHERE {' AND '.join(clauses)}
                {order_sql}
                LIMIT {b}
                """,
                (*params, safe_limit),
            ).fetchall()
        return [_row_to_episode(r) for r in rows]

    def record_decision(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: str,
        decision: DreamDecisionMutation,
        episode_id: Optional[str] = None,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[str]:
        """Record a source-turn-verified assert or retract decision statement."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        src_conv = str(decision.source_conversation_id or "").strip()
        src_turn = int(decision.source_turn_index or 0)
        if not src_conv or src_turn <= 0:
            raise ValueError("record_decision requires non-empty source_conversation_id and source_turn_index > 0.")
        ts = now_utc or utc_now_iso()
        b = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn,
                self.dialect,
                conversation_id=src_conv,
                owner_canonical_user_id=clean_owner,
                match_any_scope=True,
            )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            src_ok, src_reason, turn_timestamps = resolve_verified_turn_timestamps_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                owner_canonical_user_id=clean_owner,
                source_turns=[(src_conv, src_turn)],
            )
            if not src_ok:
                conn.rollback()
                raise ValueError(f"Decision source turn verification failed: {src_reason}")
            resolved_id, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=topic_id,
            )
            if not resolved_id:
                conn.rollback()
                raise KeyError(f"Topic {topic_id!r} not found.")
            if episode_id:
                ep_check = conn.execute(
                    f"""
                    SELECT 1 FROM dream_topic_episodes
                    WHERE episode_id = {b} AND topic_id = {b}
                      AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                    """,
                    (episode_id, resolved_id, clean_team, clean_scope, clean_owner),
                ).fetchone()
                if ep_check is None:
                    conn.rollback()
                    raise KeyError(f"Episode {episode_id!r} not found on topic {resolved_id!r}.")
            trow = conn.execute(
                f"SELECT external_content_tainted, taint_sources_json FROM dream_topic_threads WHERE topic_id = {b}",
                (resolved_id,),
            ).fetchone()
            prior_tainted = bool(trow["external_content_tainted"]) if trow is not None else False
            ids, had_retraction, _unmatched = self._apply_decision_mutations_in_tx(
                conn,
                topic_id=resolved_id,
                episode_id=episode_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                decisions=[decision],
                turn_timestamps=turn_timestamps,
                now_ts=ts,
            )
            new_tainted = prior_tainted or bool(decision.external_content_tainted)
            merged_sources = (
                list(
                    _clean_str_tuple(
                        [*(_json_loads(trow["taint_sources_json"], []) or []), *decision.taint_sources],
                        max_items=64,
                    )
                )
                if new_tainted
                else []
            )
            conn.execute(
                f"""
                UPDATE dream_topic_threads
                SET needs_resynthesis = 1,
                    external_content_tainted = {b},
                    taint_sources_json = {b},
                    updated_at_utc = {b}
                WHERE topic_id = {b}
                """,
                (1 if new_tainted else 0, _json_dumps(merged_sources), ts, resolved_id),
            )
            _refresh_topic_pretokenized_in_tx(
                conn,
                self.dialect,
                topic_id=resolved_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
            )
            _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )
            newly_tainted = (not prior_tainted) and new_tainted
            if had_retraction or newly_tainted:
                clear_stored_layer2_snapshots_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    owner_canonical_user_id=clean_owner,
                    reason="dream_decision_retracted" if had_retraction else "dream_topic_tainted",
                    threads_already_locked=True,
                )
            conn.commit()
        return ids

    def list_decisions(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: Optional[str] = None,
        statuses: Sequence[str] = ("active", "superseded", "retracted"),
        statement_kinds: Sequence[str] = ("assert", "retract"),
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[DreamDecisionRecord]:
        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        valid_statuses = [s for s in statuses if s in VALID_DECISION_STATUSES]
        valid_kinds = [k for k in statement_kinds if k in VALID_STATEMENT_KINDS]
        if not valid_statuses or not valid_kinds:
            return []
        b = self.dialect.bind
        status_marks = ", ".join(b for _ in valid_statuses)
        kind_marks = ", ".join(b for _ in valid_kinds)
        clauses = [
            f"team_id = {b}",
            f"scope_kind = {b}",
            f"owner_scope_key = {b}",
            f"status IN ({status_marks})",
            f"statement_kind IN ({kind_marks})",
            f"decision_key NOT IN ({b}, {b})",
        ]
        params: list[Any] = [
            clean_team,
            clean_scope,
            clean_owner,
            *valid_statuses,
            *valid_kinds,
            PENDING_ASSERT_DECISION_KEY,
            PENDING_RETRACT_DECISION_KEY,
        ]
        if topic_id:
            clauses.append(f"topic_id = {b}")
            params.append(str(topic_id).strip())
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM dream_topic_decisions
                WHERE {' AND '.join(clauses)}
                ORDER BY valid_from_utc ASC, source_turn_index ASC, statement_order ASC,
                         source_conversation_id ASC, decision_id ASC
                """,
                tuple(params),
            ).fetchall()
        return [_row_to_decision(r) for r in rows]

    def list_active_decisions_for_topics(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_ids: Sequence[str],
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> dict[str, list[DreamDecisionRecord]]:
        """Batch-load active assert decisions for multiple topics in one SQL query."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        clean_ids = sorted({str(t or "").strip() for t in topic_ids if str(t or "").strip()})
        if not clean_ids:
            return {}
        b = self.dialect.bind
        marks = ", ".join(b for _ in clean_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM dream_topic_decisions
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND topic_id IN ({marks})
                  AND status = 'active' AND statement_kind = 'assert'
                  AND decision_key NOT IN ({b}, {b})
                ORDER BY valid_from_utc ASC, decision_id ASC
                """,
                (
                    clean_team,
                    clean_scope,
                    clean_owner,
                    *clean_ids,
                    PENDING_ASSERT_DECISION_KEY,
                    PENDING_RETRACT_DECISION_KEY,
                ),
            ).fetchall()
        by_topic: dict[str, list[DreamDecisionRecord]] = {tid: [] for tid in clean_ids}
        for row in rows:
            rec = _row_to_decision(row)
            by_topic.setdefault(rec.topic_id, []).append(rec)
        return by_topic

    def list_retracted_or_superseded_decisions(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_ids: Optional[Sequence[str]] = None,
        limit: int = 20,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[DreamDecisionRecord]:
        """Return one enriched entry per truly closed (retracted or replaced) assertion.

        Skips restatements (superseded assertions whose normalized text matches their
        replacing assertion) so repeats never generate false badges or consume ``limit``,
        and merges the closing statement's id, reason, and taint onto the closed assertion.
        """

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        b = self.dialect.bind
        clauses = [
            f"team_id = {b}",
            f"scope_kind = {b}",
            f"owner_scope_key = {b}",
            f"decision_key NOT IN ({b}, {b})",
        ]
        params: list[Any] = [
            clean_team,
            clean_scope,
            clean_owner,
            PENDING_ASSERT_DECISION_KEY,
            PENDING_RETRACT_DECISION_KEY,
        ]
        if topic_ids is not None:
            clean_ids = sorted({str(t).strip() for t in topic_ids if str(t or "").strip()})
            if not clean_ids:
                return []
            marks = ", ".join(b for _ in clean_ids)
            clauses.append(f"topic_id IN ({marks})")
            params.extend(clean_ids)
        safe_limit = max(1, min(int(limit or 20), 100))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM dream_topic_decisions
                WHERE {' AND '.join(clauses)}
                ORDER BY COALESCE(valid_until_utc, valid_from_utc) DESC, decision_id ASC
                """,
                tuple(params),
            ).fetchall()

        records = [_row_to_decision(r) for r in rows]
        by_id = {rec.decision_id: rec for rec in records}
        active_text_by_key: dict[tuple[str, str], str] = {
            (rec.topic_id, rec.decision_key): _norm_decision_text(rec.decision_text)
            for rec in records
            if rec.statement_kind == "assert" and rec.status == "active"
        }
        closed: list[DreamDecisionRecord] = []
        for rec in records:
            if rec.statement_kind != "assert" or rec.status not in {"superseded", "retracted"}:
                continue
            rec_norm = _norm_decision_text(rec.decision_text)
            if active_text_by_key.get((rec.topic_id, rec.decision_key)) == rec_norm:
                continue
            if rec.status == "superseded":
                replacer = by_id.get(rec.superseded_by_decision_id or "")
                if replacer is not None and _norm_decision_text(replacer.decision_text) == rec_norm:
                    continue
                merged_tainted = rec.external_content_tainted or bool(
                    replacer.external_content_tainted if replacer is not None else False
                )
                merged_sources = (
                    _clean_str_tuple(
                        [*rec.taint_sources, *(replacer.taint_sources if replacer is not None else ())],
                        max_items=64,
                    )
                    if merged_tainted
                    else ()
                )
                closed.append(
                    DreamDecisionRecord(
                        decision_id=rec.decision_id,
                        topic_id=rec.topic_id,
                        episode_id=rec.episode_id,
                        team_id=rec.team_id,
                        scope_kind=rec.scope_kind,
                        owner_scope_key=rec.owner_scope_key,
                        source_conversation_id=rec.source_conversation_id,
                        source_turn_index=rec.source_turn_index,
                        statement_kind=rec.statement_kind,
                        statement_order=rec.statement_order,
                        decision_key=rec.decision_key,
                        decision_text=rec.decision_text,
                        status=rec.status,
                        superseded_by_decision_id=rec.superseded_by_decision_id,
                        retracted_by_decision_id=None,
                        target_decision_text=rec.target_decision_text,
                        retraction_reason=rec.retraction_reason,
                        external_content_tainted=merged_tainted,
                        taint_sources=merged_sources,
                        valid_from_utc=rec.valid_from_utc,
                        valid_until_utc=rec.valid_until_utc,
                        recorded_at_utc=rec.recorded_at_utc,
                        updated_at_utc=rec.updated_at_utc,
                    )
                )
            else:
                closer = by_id.get(rec.retracted_by_decision_id or "")
                merged_tainted = rec.external_content_tainted or bool(
                    closer.external_content_tainted if closer is not None else False
                )
                merged_sources = (
                    _clean_str_tuple(
                        [*rec.taint_sources, *(closer.taint_sources if closer is not None else ())],
                        max_items=64,
                    )
                    if merged_tainted
                    else ()
                )
                reason = (
                    (closer.retraction_reason if closer is not None and closer.retraction_reason else None)
                    or rec.retraction_reason
                )
                closed.append(
                    DreamDecisionRecord(
                        decision_id=rec.decision_id,
                        topic_id=rec.topic_id,
                        episode_id=rec.episode_id,
                        team_id=rec.team_id,
                        scope_kind=rec.scope_kind,
                        owner_scope_key=rec.owner_scope_key,
                        source_conversation_id=rec.source_conversation_id,
                        source_turn_index=rec.source_turn_index,
                        statement_kind=rec.statement_kind,
                        statement_order=rec.statement_order,
                        decision_key=rec.decision_key,
                        decision_text=rec.decision_text,
                        status=rec.status,
                        superseded_by_decision_id=None,
                        retracted_by_decision_id=rec.retracted_by_decision_id,
                        target_decision_text=closer.target_decision_text if closer is not None else rec.target_decision_text,
                        retraction_reason=reason,
                        external_content_tainted=merged_tainted,
                        taint_sources=merged_sources,
                        valid_from_utc=rec.valid_from_utc,
                        valid_until_utc=rec.valid_until_utc,
                        recorded_at_utc=rec.recorded_at_utc,
                        updated_at_utc=rec.updated_at_utc,
                    )
                )
            if len(closed) >= safe_limit:
                break
        return closed

    def add_cues(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: str,
        episode_id: str,
        cues: Sequence[DreamCueInput],
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> int:
        """Anchor word-only cues to an untainted episode after verifying every cue's source turn in-tx."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        if not cues:
            return 0
        source_turns: list[tuple[str, int]] = []
        for cue in cues:
            cid = str(cue.source_conversation_id or "").strip()
            t_idx = int(cue.source_turn_index or 0)
            if not cid or t_idx <= 0:
                raise ValueError("Every cue in add_cues requires source_conversation_id and source_turn_index > 0.")
            source_turns.append((cid, t_idx))
        source_conv_ids = sorted({cid for cid, _ in source_turns})

        ts = now_utc or utc_now_iso()
        b = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn,
                self.dialect,
                conversation_ids=source_conv_ids,
                owner_canonical_user_id=clean_owner,
                match_any_scope=True,
            )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            turns_ok, _reason = verify_turns_exist_for_owner_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                owner_canonical_user_id=clean_owner,
                source_turns=source_turns,
            )
            if not turns_ok:
                conn.rollback()
                return 0
            resolved_id, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=topic_id,
            )
            if not resolved_id:
                conn.rollback()
                return 0
            ep = conn.execute(
                f"""
                SELECT episode_id, external_content_tainted
                FROM dream_topic_episodes
                WHERE episode_id = {b} AND topic_id = {b}
                  AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (episode_id, resolved_id, clean_team, clean_scope, clean_owner),
            ).fetchone()
            if ep is None or bool(ep["external_content_tainted"]):
                conn.rollback()
                return 0
            inserted = self._insert_cues_in_tx(
                conn,
                topic_id=resolved_id,
                episode_id=episode_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                cues=cues,
                now_ts=ts,
            )
            if inserted > 0:
                _bump_index_version_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                    now_ts=ts,
                )
            conn.commit()
        return inserted

    def list_cues(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[DreamCueRecord]:
        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        b = self.dialect.bind
        clauses = [f"team_id = {b}", f"scope_kind = {b}", f"owner_scope_key = {b}"]
        params: list[Any] = [clean_team, clean_scope, clean_owner]
        if topic_id:
            clauses.append(f"topic_id = {b}")
            params.append(str(topic_id).strip())
        if episode_id:
            clauses.append(f"episode_id = {b}")
            params.append(str(episode_id).strip())
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM dream_topic_cues
                WHERE {' AND '.join(clauses)}
                ORDER BY created_at_utc ASC, cue_id ASC
                """,
                tuple(params),
            ).fetchall()
        return [_row_to_cue(r) for r in rows]

    def add_edge(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        src_topic_id: str,
        dst_topic_id: str,
        relation: str = "related",
        weight: float = 1.0,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> DreamEdgeRecord:
        """Create a directed topic edge strictly between two topics owned by ``(team_id, owner_scope_key)``."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        if relation not in VALID_EDGE_RELATIONS:
            raise ValueError(f"Invalid edge relation: {relation!r}")
        ts = now_utc or utc_now_iso()
        edge_id = new_id("dedge")
        b = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            resolved_src, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=src_topic_id,
            )
            resolved_dst, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=dst_topic_id,
            )
            if not resolved_src or not resolved_dst:
                conn.rollback()
                raise KeyError("Both src_topic_id and dst_topic_id must exist for this owner.")
            if resolved_src == resolved_dst:
                conn.rollback()
                raise ValueError("Cannot create a self-edge on the same canonical topic.")
            conn.execute(
                f"""
                INSERT INTO dream_topic_edges (
                    edge_id, team_id, scope_kind, owner_scope_key,
                    src_topic_id, dst_topic_id, relation, weight, created_at_utc, updated_at_utc
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                """,
                (
                    edge_id,
                    clean_team,
                    clean_scope,
                    clean_owner,
                    resolved_src,
                    resolved_dst,
                    relation,
                    float(weight),
                    ts,
                    ts,
                ),
            )
            _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )
            row = conn.execute(
                f"SELECT * FROM dream_topic_edges WHERE edge_id = {b}",
                (edge_id,),
            ).fetchone()
            conn.commit()
        return _row_to_edge(row)

    def upsert_tag_alias(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        alias_tag: str,
        canonical_tag: str,
        episode_id: str,
        topic_id: Optional[str] = None,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> DreamTagAliasRecord:
        """Upsert an episode-anchored tag alias strictly for topics/episodes owned by the caller."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        a_norm = normalize_dream_slug(alias_tag, fallback="")
        c_norm = normalize_dream_slug(canonical_tag, fallback="")
        clean_ep = str(episode_id or "").strip()
        if not a_norm or not c_norm:
            raise ValueError("alias_tag and canonical_tag must be non-empty.")
        if not clean_ep:
            raise ValueError("upsert_tag_alias requires a non-empty episode_id for cleanup attribution.")
        ts = now_utc or utc_now_iso()
        b = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            resolved_tid: Optional[str] = None
            if topic_id is not None and str(topic_id).strip():
                resolved_tid, _ = _resolve_topic_id_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                    topic_id=str(topic_id).strip(),
                )
                if not resolved_tid:
                    conn.rollback()
                    raise KeyError(f"Topic {topic_id!r} not found for this owner.")
            ep_row = conn.execute(
                f"""
                SELECT topic_id FROM dream_topic_episodes
                WHERE episode_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (clean_ep, clean_team, clean_scope, clean_owner),
            ).fetchone()
            if ep_row is None:
                conn.rollback()
                raise KeyError(f"Episode {clean_ep!r} not found for this owner.")
            ep_tid = str(ep_row["topic_id"])
            if resolved_tid is not None and ep_tid != resolved_tid:
                conn.rollback()
                raise KeyError(f"Episode {clean_ep!r} does not belong to topic {resolved_tid!r}.")
            resolved_tid = ep_tid

            conn.execute(
                f"""
                INSERT INTO dream_tag_aliases (
                    team_id, scope_kind, owner_scope_key, alias_tag, canonical_tag,
                    topic_id, episode_id, created_at_utc, updated_at_utc
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                ON CONFLICT (team_id, scope_kind, owner_scope_key, alias_tag) DO UPDATE SET
                    canonical_tag = EXCLUDED.canonical_tag,
                    topic_id = EXCLUDED.topic_id,
                    episode_id = EXCLUDED.episode_id,
                    updated_at_utc = EXCLUDED.updated_at_utc
                """,
                (clean_team, clean_scope, clean_owner, a_norm, c_norm, resolved_tid, clean_ep, ts, ts),
            )
            _refresh_topic_pretokenized_in_tx(
                conn,
                self.dialect,
                topic_id=resolved_tid,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
            )
            _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )
            row = conn.execute(
                f"""
                SELECT * FROM dream_tag_aliases
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b} AND alias_tag = {b}
                """,
                (clean_team, clean_scope, clean_owner, a_norm),
            ).fetchone()
            conn.commit()
        return _row_to_alias(row)

    def resolve_tag_alias(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        alias_tag: str,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> Optional[DreamTagAliasRecord]:
        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        a_norm = normalize_dream_slug(alias_tag, fallback="")
        if not a_norm:
            return None
        b = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM dream_tag_aliases
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b} AND alias_tag = {b}
                """,
                (clean_team, clean_scope, clean_owner, a_norm),
            ).fetchone()
        return _row_to_alias(row) if row is not None else None


def create_dream_topic_repository(
    settings: StorageSettings,
    *,
    logger_: Optional[logging.Logger] = None,
) -> DreamTopicRepository:
    """Factory creating the dual-backend DreamTopicRepository."""

    return DreamTopicRepository(settings, logger_=logger_)


# -- History Cleanup Cascade (in-tx, single-writer owned by this module) ----------------


def cleanup_dream_topics_for_turns_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
    conversation_id: str,
    through_turn_index: int,
    dream_lock_already_held: bool = False,
    threads_already_locked: bool = False,
    now_utc: Optional[str] = None,
) -> DreamCleanupStats:
    """Cascade conversation turn deletions through all ``dream_*`` tables inside the caller's tx."""

    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    clean_conv = str(conversation_id or "").strip()
    cutoff = int(through_turn_index or 0)
    if not (clean_team and clean_person and clean_conv and cutoff > 0):
        return DreamCleanupStats()
    if not table_exists(conn, dialect, "dream_topic_threads"):
        return DreamCleanupStats()

    if not threads_already_locked:
        lock_conversation_threads_for_snapshot_clear_in_tx(
            conn,
            dialect,
            conversation_id=clean_conv,
            owner_canonical_user_id=clean_person,
            match_any_scope=True,
        )
    if not dream_lock_already_held:
        acquire_dream_topic_write_lock_in_tx(conn, dialect)

    ts = now_utc or utc_now_iso()
    b = dialect.bind
    affected_topics: set[str] = set()
    timelines_to_recompute: set[tuple[str, str]] = set()
    deleted_cues = 0
    deleted_decisions = 0
    deleted_aliases = 0
    deleted_edges = 0
    deleted_episodes = 0
    deleted_topics = 0
    rebuilt_topics = 0
    unmarked_turns = 0

    # 1. Delete cues sourced from deleted turns in conversation_id (uses source index; covers dragged-thread cues).
    if table_exists(conn, dialect, "dream_topic_cues"):
        cue_topic_rows = conn.execute(
            f"""
            SELECT DISTINCT topic_id FROM dream_topic_cues
            WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}
              AND source_conversation_id = {b} AND source_turn_index > 0 AND source_turn_index <= {b}
            """,
            (clean_team, clean_person, clean_conv, cutoff),
        ).fetchall()
        for r in cue_topic_rows:
            affected_topics.add(str(r["topic_id"]))
        cur = conn.execute(
            f"""
            DELETE FROM dream_topic_cues
            WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}
              AND source_conversation_id = {b} AND source_turn_index > 0 AND source_turn_index <= {b}
            """,
            (clean_team, clean_person, clean_conv, cutoff),
        )
        deleted_cues += max(0, int(cur.rowcount or 0))

    # 2. Identify episodes in conversation_id touching any deleted turn (<= cutoff).
    surviving_turns_to_unmark: set[int] = set()
    invalidated_episode_ids: list[str] = []
    if table_exists(conn, dialect, "dream_topic_episodes"):
        ep_rows = conn.execute(
            f"""
            SELECT episode_id, topic_id, turn_indices_json
            FROM dream_topic_episodes
            WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}
              AND conversation_id = {b}
            """,
            (clean_team, clean_person, clean_conv),
        ).fetchall()
        for erow in ep_rows:
            turns = [int(x) for x in (_json_loads(erow["turn_indices_json"], []) or []) if isinstance(x, int)]
            if any(t <= cutoff for t in turns):
                invalidated_episode_ids.append(str(erow["episode_id"]))
                affected_topics.add(str(erow["topic_id"]))
                for t in turns:
                    if t > cutoff:
                        surviving_turns_to_unmark.add(t)

    # 3. Delete decision statement rows sourced from deleted turns (indexed) or invalidated episodes, then replay.
    if table_exists(conn, dialect, "dream_topic_decisions"):
        src_dec_keys = conn.execute(
            f"""
            SELECT DISTINCT topic_id, decision_key FROM dream_topic_decisions
            WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}
              AND source_conversation_id = {b} AND source_turn_index > 0 AND source_turn_index <= {b}
            """,
            (clean_team, clean_person, clean_conv, cutoff),
        ).fetchall()
        for r in src_dec_keys:
            tid = str(r["topic_id"])
            affected_topics.add(tid)
            timelines_to_recompute.add((tid, str(r["decision_key"])))
        cur = conn.execute(
            f"""
            DELETE FROM dream_topic_decisions
            WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}
              AND source_conversation_id = {b} AND source_turn_index > 0 AND source_turn_index <= {b}
            """,
            (clean_team, clean_person, clean_conv, cutoff),
        )
        deleted_decisions += max(0, int(cur.rowcount or 0))

        for ep_id in invalidated_episode_ids:
            ep_dec_keys = conn.execute(
                f"SELECT DISTINCT topic_id, decision_key FROM dream_topic_decisions WHERE episode_id = {b}",
                (ep_id,),
            ).fetchall()
            for r in ep_dec_keys:
                tid = str(r["topic_id"])
                affected_topics.add(tid)
                timelines_to_recompute.add((tid, str(r["decision_key"])))
            cur = conn.execute(f"DELETE FROM dream_topic_decisions WHERE episode_id = {b}", (ep_id,))
            deleted_decisions += max(0, int(cur.rowcount or 0))

    # 4. Delete invalidated episodes and their anchored cues; re-anchor or delete aliases cleanly.
    for ep_id in invalidated_episode_ids:
        if table_exists(conn, dialect, "dream_topic_cues"):
            cur = conn.execute(f"DELETE FROM dream_topic_cues WHERE episode_id = {b}", (ep_id,))
            deleted_cues += max(0, int(cur.rowcount or 0))
        cur = conn.execute(f"DELETE FROM dream_topic_episodes WHERE episode_id = {b}", (ep_id,))
        deleted_episodes += max(0, int(cur.rowcount or 0))

    if invalidated_episode_ids and table_exists(conn, dialect, "dream_tag_aliases"):
        for ep_id in invalidated_episode_ids:
            alias_rows = conn.execute(
                f"""
                SELECT team_id, scope_kind, owner_scope_key, alias_tag, topic_id
                FROM dream_tag_aliases
                WHERE episode_id = {b}
                """,
                (ep_id,),
            ).fetchall()
            for arow in alias_rows:
                a_tag = str(arow["alias_tag"] or "")
                a_tid = str(arow["topic_id"] or "")
                replacement_ep_id: Optional[str] = None
                if a_tid and a_tag:
                    surviving_eps = conn.execute(
                        f"""
                        SELECT episode_id, episode_title, topic_slug
                        FROM dream_topic_episodes
                        WHERE topic_id = {b}
                        ORDER BY ended_at_utc DESC, episode_id DESC
                        """,
                        (a_tid,),
                    ).fetchall()
                    for sep in surviving_eps:
                        ep_title_slug = normalize_dream_slug(str(sep["episode_title"] or ""), fallback="")
                        ep_topic_slug = normalize_dream_slug(str(sep["topic_slug"] or ""), fallback="")
                        if ep_title_slug == a_tag or ep_topic_slug == a_tag:
                            replacement_ep_id = str(sep["episode_id"])
                            break
                if replacement_ep_id:
                    conn.execute(
                        f"""
                        UPDATE dream_tag_aliases
                        SET episode_id = {b}, updated_at_utc = {b}
                        WHERE team_id = {b} AND scope_kind = {b}
                          AND owner_scope_key = {b} AND alias_tag = {b}
                        """,
                        (
                            replacement_ep_id,
                            ts,
                            arow["team_id"],
                            arow["scope_kind"],
                            arow["owner_scope_key"],
                            a_tag,
                        ),
                    )
                else:
                    cur = conn.execute(
                        f"""
                        DELETE FROM dream_tag_aliases
                        WHERE team_id = {b} AND scope_kind = {b}
                          AND owner_scope_key = {b} AND alias_tag = {b}
                        """,
                        (arow["team_id"], arow["scope_kind"], arow["owner_scope_key"], a_tag),
                    )
                    deleted_aliases += max(0, int(cur.rowcount or 0))

    if surviving_turns_to_unmark:
        unmarked_turns += clear_dream_consolidation_marks_for_turns_in_tx(
            conn,
            dialect,
            conversation_id=clean_conv,
            turn_indices=sorted(surviving_turns_to_unmark),
        )

    # 5. Re-derive any inherited decision keys whose originating turns were deleted, then replay timelines.
    rebound_timelines: set[tuple[str, str]] = set()
    for tid, dkey in sorted(timelines_to_recompute):
        new_key = _rebind_orphaned_decision_key_in_tx(
            conn,
            dialect,
            topic_id=tid,
            team_id=clean_team,
            scope_kind=SCOPE_KIND_PERSONAL,
            owner_scope_key=clean_person,
            decision_key=dkey,
            now_ts=ts,
        )
        rebound_timelines.add((tid, new_key or dkey))
    for tid, dkey in sorted(rebound_timelines):
        _recompute_decision_timeline_in_tx(
            conn,
            dialect,
            topic_id=tid,
            team_id=clean_team,
            scope_kind=SCOPE_KIND_PERSONAL,
            owner_scope_key=clean_person,
            decision_key=dkey,
            now_ts=ts,
        )

    # 6. Rebuild or delete every affected topic strictly from surviving intact episodes.
    relocated_home_topics: set[str] = set()
    for tid in sorted(affected_topics):
        was_deleted, d_dec, d_cue, d_alias, d_edge, home_tids = _rebuild_topic_from_intact_episodes_in_tx(
            conn,
            dialect,
            topic_id=tid,
            team_id=clean_team,
            scope_kind=SCOPE_KIND_PERSONAL,
            owner_scope_key=clean_person,
            now_ts=ts,
        )
        deleted_decisions += d_dec
        deleted_cues += d_cue
        deleted_aliases += d_alias
        deleted_edges += d_edge
        relocated_home_topics.update(home_tids)
        if was_deleted:
            deleted_topics += 1
        else:
            rebuilt_topics += 1

    # 7. After all empty-topic relocations complete, re-resolve deferred decision links on each
    # surviving home topic so relocated multi-step chains (drops/replacements) stay linked.
    for htid in sorted(relocated_home_topics):
        extra_keys, _rebound, _unmatched = _resolve_deferred_decision_links_in_tx(
            conn,
            dialect,
            topic_id=htid,
            team_id=clean_team,
            scope_kind=SCOPE_KIND_PERSONAL,
            owner_scope_key=clean_person,
            now_ts=ts,
        )
        for dkey in sorted(extra_keys):
            _recompute_decision_timeline_in_tx(
                conn,
                dialect,
                topic_id=htid,
                team_id=clean_team,
                scope_kind=SCOPE_KIND_PERSONAL,
                owner_scope_key=clean_person,
                decision_key=dkey,
                now_ts=ts,
            )
        if extra_keys:
            _refresh_topic_pretokenized_in_tx(
                conn,
                dialect,
                topic_id=htid,
                team_id=clean_team,
                scope_kind=SCOPE_KIND_PERSONAL,
                owner_scope_key=clean_person,
            )

    snapshots_cleared = 0
    if table_exists(conn, dialect, "dream_index_version"):
        _bump_index_version_in_tx(
            conn,
            dialect,
            team_id=clean_team,
            scope_kind=SCOPE_KIND_PERSONAL,
            owner_scope_key=clean_person,
            now_ts=ts,
        )
    if affected_topics or deleted_cues or deleted_decisions or deleted_episodes:
        snapshots_cleared = clear_stored_layer2_snapshots_in_tx(
            conn,
            dialect,
            team_id=clean_team,
            owner_canonical_user_id=clean_person,
            reason="history_cleanup_dream",
            threads_already_locked=True,
        )

    return DreamCleanupStats(
        deleted_episodes=deleted_episodes,
        deleted_topics=deleted_topics,
        rebuilt_topics=rebuilt_topics,
        deleted_decisions=deleted_decisions,
        deleted_cues=deleted_cues,
        deleted_aliases=deleted_aliases,
        deleted_edges=deleted_edges,
        unmarked_turns=unmarked_turns,
        snapshots_cleared=snapshots_cleared,
        touched_topic_ids=tuple(sorted(affected_topics)),
    )


# -- Person Departure Hold / Restore / Purge (in-tx, explicit static SQL) ---------------


def _append_held_rows_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
    source_table: str,
    rows: Sequence[Any],
    position: int,
    held_at: str,
) -> int:
    b = dialect.bind
    pos = position
    for row in rows:
        encoded = {k: _encode_held_value(v) for k, v in _row_to_dict(row).items()}
        conn.execute(
            f"""
            INSERT INTO dream_topic_held_rows (
                held_row_id, team_id, person_id, position, source_table, row_json, held_at_utc
            ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b})
            """,
            (new_id("dheld"), team_id, person_id, pos, source_table, _json_dumps(encoded), held_at),
        )
        pos += 1
    return pos


def hold_person_dream_topics_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
    held_at: Optional[str] = None,
) -> int:
    """Move all of a departing person's ``dream_*`` rows into ``dream_topic_held_rows`` in-tx."""

    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    if not (clean_team and clean_person) or not table_exists(conn, dialect, "dream_topic_threads"):
        return 0
    if not table_exists(conn, dialect, "dream_topic_held_rows"):
        return 0

    acquire_dream_topic_write_lock_in_tx(conn, dialect)
    ts = held_at or utc_now_iso()
    b = dialect.bind
    row = conn.execute(
        f"SELECT MAX(position) FROM dream_topic_held_rows WHERE team_id = {b} AND person_id = {b}",
        (clean_team, clean_person),
    ).fetchone()
    start_pos = int(row[0]) + 1 if row and row[0] is not None else 0
    pos = start_pos

    if table_exists(conn, dialect, "dream_topic_threads"):
        rows = conn.execute(
            f"SELECT * FROM dream_topic_threads WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
            (clean_team, clean_person),
        ).fetchall()
        pos = _append_held_rows_in_tx(
            conn, dialect, team_id=clean_team, person_id=clean_person, source_table="dream_topic_threads", rows=rows, position=pos, held_at=ts
        )
    if table_exists(conn, dialect, "dream_topic_episodes"):
        rows = conn.execute(
            f"SELECT * FROM dream_topic_episodes WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
            (clean_team, clean_person),
        ).fetchall()
        pos = _append_held_rows_in_tx(
            conn, dialect, team_id=clean_team, person_id=clean_person, source_table="dream_topic_episodes", rows=rows, position=pos, held_at=ts
        )
    if table_exists(conn, dialect, "dream_topic_decisions"):
        rows = conn.execute(
            f"SELECT * FROM dream_topic_decisions WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
            (clean_team, clean_person),
        ).fetchall()
        pos = _append_held_rows_in_tx(
            conn, dialect, team_id=clean_team, person_id=clean_person, source_table="dream_topic_decisions", rows=rows, position=pos, held_at=ts
        )
    if table_exists(conn, dialect, "dream_topic_edges"):
        rows = conn.execute(
            f"SELECT * FROM dream_topic_edges WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
            (clean_team, clean_person),
        ).fetchall()
        pos = _append_held_rows_in_tx(
            conn, dialect, team_id=clean_team, person_id=clean_person, source_table="dream_topic_edges", rows=rows, position=pos, held_at=ts
        )
    if table_exists(conn, dialect, "dream_tag_aliases"):
        rows = conn.execute(
            f"SELECT * FROM dream_tag_aliases WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
            (clean_team, clean_person),
        ).fetchall()
        pos = _append_held_rows_in_tx(
            conn, dialect, team_id=clean_team, person_id=clean_person, source_table="dream_tag_aliases", rows=rows, position=pos, held_at=ts
        )
    if table_exists(conn, dialect, "dream_topic_cues"):
        rows = conn.execute(
            f"SELECT * FROM dream_topic_cues WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
            (clean_team, clean_person),
        ).fetchall()
        pos = _append_held_rows_in_tx(
            conn, dialect, team_id=clean_team, person_id=clean_person, source_table="dream_topic_cues", rows=rows, position=pos, held_at=ts
        )
    if table_exists(conn, dialect, "dream_index_version"):
        rows = conn.execute(
            f"SELECT * FROM dream_index_version WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
            (clean_team, clean_person),
        ).fetchall()
        pos = _append_held_rows_in_tx(
            conn, dialect, team_id=clean_team, person_id=clean_person, source_table="dream_index_version", rows=rows, position=pos, held_at=ts
        )

    _delete_live_dream_rows_for_person_in_tx(conn, dialect, team_id=clean_team, person_id=clean_person)
    return pos - start_pos


def _delete_live_dream_rows_for_person_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
) -> int:
    b = dialect.bind
    deleted = 0
    if table_exists(conn, dialect, "dream_topic_cues"):
        deleted += max(
            0,
            int(
                conn.execute(
                    f"DELETE FROM dream_topic_cues WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
                    (team_id, person_id),
                ).rowcount
                or 0
            ),
        )
    if table_exists(conn, dialect, "dream_tag_aliases"):
        deleted += max(
            0,
            int(
                conn.execute(
                    f"DELETE FROM dream_tag_aliases WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
                    (team_id, person_id),
                ).rowcount
                or 0
            ),
        )
    if table_exists(conn, dialect, "dream_topic_edges"):
        deleted += max(
            0,
            int(
                conn.execute(
                    f"DELETE FROM dream_topic_edges WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
                    (team_id, person_id),
                ).rowcount
                or 0
            ),
        )
    if table_exists(conn, dialect, "dream_topic_decisions"):
        deleted += max(
            0,
            int(
                conn.execute(
                    f"DELETE FROM dream_topic_decisions WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
                    (team_id, person_id),
                ).rowcount
                or 0
            ),
        )
    if table_exists(conn, dialect, "dream_topic_episodes"):
        deleted += max(
            0,
            int(
                conn.execute(
                    f"DELETE FROM dream_topic_episodes WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
                    (team_id, person_id),
                ).rowcount
                or 0
            ),
        )
    if table_exists(conn, dialect, "dream_topic_threads"):
        deleted += max(
            0,
            int(
                conn.execute(
                    f"DELETE FROM dream_topic_threads WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
                    (team_id, person_id),
                ).rowcount
                or 0
            ),
        )
    if table_exists(conn, dialect, "dream_index_version"):
        deleted += max(
            0,
            int(
                conn.execute(
                    f"DELETE FROM dream_index_version WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}",
                    (team_id, person_id),
                ).rowcount
                or 0
            ),
        )
    return deleted


def restore_held_person_dream_topics_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
) -> int:
    """Restore a returning person's held ``dream_*`` rows and assign a fresh ``generation_id`` in-tx."""

    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    if not (clean_team and clean_person) or not table_exists(conn, dialect, "dream_topic_held_rows"):
        return 0

    acquire_dream_topic_write_lock_in_tx(conn, dialect)
    b = dialect.bind
    lock = " FOR UPDATE" if dialect is POSTGRES else ""
    rows = conn.execute(
        f"""
        SELECT held_row_id, source_table, row_json
        FROM dream_topic_held_rows
        WHERE team_id = {b} AND person_id = {b}
        ORDER BY position ASC{lock}
        """,
        (clean_team, clean_person),
    ).fetchall()
    if not rows:
        return 0

    restored = 0
    for r in rows:
        table = str(r["source_table"])
        data = {k: _decode_held_value(v) for k, v in (_json_loads(r["row_json"], {}) or {}).items()}
        if table == "dream_topic_threads" and table_exists(conn, dialect, "dream_topic_threads"):
            cur = conn.execute(
                f"""
                INSERT INTO dream_topic_threads (
                    topic_id, team_id, scope_kind, owner_scope_key, slug, title, status,
                    summary_text, open_loops_json, tags_json, linked_records_json,
                    external_content_tainted, taint_sources_json, merged_into_topic_id,
                    activation_score, touch_count, touches_since_synthesis, needs_resynthesis,
                    summary_rebuilt_at_utc, first_seen_at_utc, last_active_at_utc,
                    epoch_inserted_seq, pretokenized_text,
                    card_embedding, card_embedding_scale, card_embedding_dim,
                    created_at_utc, updated_at_utc,
                    sensitivity, sensitivity_set_by, sensitivity_told_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b}
                ) ON CONFLICT DO NOTHING
                """,
                (
                    data.get("topic_id"), data.get("team_id"), data.get("scope_kind", "personal"),
                    data.get("owner_scope_key"), data.get("slug"), data.get("title"), data.get("status", "active"),
                    data.get("summary_text", ""), data.get("open_loops_json", "[]"), data.get("tags_json", "[]"),
                    data.get("linked_records_json", "{}"), data.get("external_content_tainted", 0),
                    data.get("taint_sources_json", "[]"), data.get("merged_into_topic_id"),
                    data.get("activation_score", 1.0), data.get("touch_count", 0),
                    data.get("touches_since_synthesis", 0), data.get("needs_resynthesis", 0),
                    data.get("summary_rebuilt_at_utc"), data.get("first_seen_at_utc"), data.get("last_active_at_utc"),
                    data.get("epoch_inserted_seq", 0), data.get("pretokenized_text", ""),
                    data.get("card_embedding"), data.get("card_embedding_scale"), data.get("card_embedding_dim"),
                    data.get("created_at_utc"), data.get("updated_at_utc"),
                    data.get("sensitivity"), data.get("sensitivity_set_by"), data.get("sensitivity_told_at_utc"),
                ),
            )
            restored += max(0, int(cur.rowcount or 0))
        elif table == "dream_topic_episodes" and table_exists(conn, dialect, "dream_topic_episodes"):
            cur = conn.execute(
                f"""
                INSERT INTO dream_topic_episodes (
                    episode_id, topic_id, team_id, scope_kind, owner_scope_key,
                    conversation_id, turn_indices_json, episode_title, episode_summary,
                    topic_title, topic_slug,
                    open_loops_json, tags_json, citations_json,
                    external_content_tainted, taint_sources_json,
                    started_at_utc, ended_at_utc, created_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b}, {b}
                ) ON CONFLICT DO NOTHING
                """,
                (
                    data.get("episode_id"), data.get("topic_id"), data.get("team_id"),
                    data.get("scope_kind", "personal"), data.get("owner_scope_key"),
                    data.get("conversation_id"), data.get("turn_indices_json", "[]"),
                    data.get("episode_title", ""), data.get("episode_summary", ""),
                    data.get("topic_title"), data.get("topic_slug"),
                    data.get("open_loops_json", "[]"), data.get("tags_json", "[]"),
                    data.get("citations_json", "{}"), data.get("external_content_tainted", 0),
                    data.get("taint_sources_json", "[]"), data.get("started_at_utc"),
                    data.get("ended_at_utc"), data.get("created_at_utc"), data.get("updated_at_utc"),
                ),
            )
            restored += max(0, int(cur.rowcount or 0))
        elif table == "dream_topic_decisions" and table_exists(conn, dialect, "dream_topic_decisions"):
            cur = conn.execute(
                f"""
                INSERT INTO dream_topic_decisions (
                    decision_id, topic_id, episode_id, team_id, scope_kind, owner_scope_key,
                    source_conversation_id, source_turn_index, statement_kind, statement_order,
                    decision_key, decision_text, status, superseded_by_decision_id,
                    retracted_by_decision_id, target_decision_text, target_decision_sha256,
                    deferred_target_fragment, own_decision_key, allow_cross_topic_rebind,
                    retraction_reason, external_content_tainted, taint_sources_json,
                    valid_from_utc, valid_until_utc, recorded_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b}, {b}, {b}
                ) ON CONFLICT DO NOTHING
                """,
                (
                    data.get("decision_id"), data.get("topic_id"), data.get("episode_id"),
                    data.get("team_id"), data.get("scope_kind", "personal"), data.get("owner_scope_key"),
                    data.get("source_conversation_id", ""), data.get("source_turn_index", 0),
                    data.get("statement_kind", "assert"), data.get("statement_order", 0),
                    data.get("decision_key"), data.get("decision_text"), data.get("status", "active"),
                    data.get("superseded_by_decision_id"), data.get("retracted_by_decision_id"),
                    data.get("target_decision_text"), data.get("target_decision_sha256"),
                    data.get("deferred_target_fragment"), data.get("own_decision_key"),
                    data.get("allow_cross_topic_rebind", 0), data.get("retraction_reason"),
                    data.get("external_content_tainted", 0), data.get("taint_sources_json", "[]"),
                    data.get("valid_from_utc"), data.get("valid_until_utc"),
                    data.get("recorded_at_utc"), data.get("updated_at_utc"),
                ),
            )
            restored += max(0, int(cur.rowcount or 0))
        elif table == "dream_topic_edges" and table_exists(conn, dialect, "dream_topic_edges"):
            cur = conn.execute(
                f"""
                INSERT INTO dream_topic_edges (
                    edge_id, team_id, scope_kind, owner_scope_key,
                    src_topic_id, dst_topic_id, relation, weight, created_at_utc, updated_at_utc
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                ON CONFLICT DO NOTHING
                """,
                (
                    data.get("edge_id"), data.get("team_id"), data.get("scope_kind", "personal"),
                    data.get("owner_scope_key"), data.get("src_topic_id"), data.get("dst_topic_id"),
                    data.get("relation", "related"), data.get("weight", 1.0),
                    data.get("created_at_utc"), data.get("updated_at_utc"),
                ),
            )
            restored += max(0, int(cur.rowcount or 0))
        elif table == "dream_tag_aliases" and table_exists(conn, dialect, "dream_tag_aliases"):
            cur = conn.execute(
                f"""
                INSERT INTO dream_tag_aliases (
                    team_id, scope_kind, owner_scope_key, alias_tag, canonical_tag,
                    topic_id, episode_id, created_at_utc, updated_at_utc
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                ON CONFLICT DO NOTHING
                """,
                (
                    data.get("team_id"), data.get("scope_kind", "personal"), data.get("owner_scope_key"),
                    data.get("alias_tag"), data.get("canonical_tag"), data.get("topic_id"),
                    data.get("episode_id", ""), data.get("created_at_utc"), data.get("updated_at_utc"),
                ),
            )
            restored += max(0, int(cur.rowcount or 0))
        elif table == "dream_topic_cues" and table_exists(conn, dialect, "dream_topic_cues"):
            cur = conn.execute(
                f"""
                INSERT INTO dream_topic_cues (
                    cue_id, topic_id, episode_id, team_id, scope_kind, owner_scope_key,
                    source_conversation_id, source_turn_index, cue_word, origin, weight, created_at_utc
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                ON CONFLICT DO NOTHING
                """,
                (
                    data.get("cue_id"), data.get("topic_id"), data.get("episode_id"),
                    data.get("team_id"), data.get("scope_kind", "personal"), data.get("owner_scope_key"),
                    data.get("source_conversation_id", ""), data.get("source_turn_index", 0),
                    data.get("cue_word"), data.get("origin", "dream"),
                    data.get("weight", 1.0), data.get("created_at_utc"),
                ),
            )
            restored += max(0, int(cur.rowcount or 0))
        elif table == "dream_index_version" and table_exists(conn, dialect, "dream_index_version"):
            cur = conn.execute(
                f"""
                INSERT INTO dream_index_version (
                    team_id, scope_kind, owner_scope_key, generation_id, version, updated_at_utc
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b})
                ON CONFLICT (team_id, scope_kind, owner_scope_key) DO UPDATE SET
                    generation_id = EXCLUDED.generation_id,
                    version = dream_index_version.version + 1,
                    updated_at_utc = EXCLUDED.updated_at_utc
                """,
                (
                    data.get("team_id", clean_team),
                    data.get("scope_kind", SCOPE_KIND_PERSONAL),
                    data.get("owner_scope_key", clean_person),
                    new_id("dream_gen"),
                    int(data.get("version") or 0) + 1,
                    utc_now_iso(),
                ),
            )
            restored += max(0, int(cur.rowcount or 0))
        else:
            logger.warning(
                "Skipped unknown or missing table during Dream topic restore. "
                "event=dream_topic_restore_table_skipped person_id=%s table=%s",
                clean_person,
                table,
            )

    conn.execute(
        f"DELETE FROM dream_topic_held_rows WHERE team_id = {b} AND person_id = {b}",
        (clean_team, clean_person),
    )
    return restored


def purge_held_person_dream_topics_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
) -> int:
    """Permanently purge all held and live ``dream_*`` rows for ``(team_id, person_id)`` in-tx."""

    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    if not (clean_team and clean_person):
        return 0
    has_any = any(
        table_exists(conn, dialect, tbl)
        for tbl in ("dream_topic_held_rows", "dream_topic_threads", "dream_index_version")
    )
    if not has_any:
        return 0

    acquire_dream_topic_write_lock_in_tx(conn, dialect)
    b = dialect.bind
    deleted = 0
    if table_exists(conn, dialect, "dream_topic_held_rows"):
        cur = conn.execute(
            f"DELETE FROM dream_topic_held_rows WHERE team_id = {b} AND person_id = {b}",
            (clean_team, clean_person),
        )
        deleted += max(0, int(cur.rowcount or 0))
    deleted += _delete_live_dream_rows_for_person_in_tx(
        conn, dialect, team_id=clean_team, person_id=clean_person
    )
    return deleted


__all__ = [
    "DreamCleanupStats",
    "DreamCueInput",
    "DreamCueRecord",
    "DreamDecisionMutation",
    "DreamDecisionRecord",
    "DreamEdgeRecord",
    "DreamEpisodeCommitResult",
    "DreamEpisodeRecord",
    "DreamIndexVersion",
    "DreamOwnerRankerSnapshot",
    "DreamRedirectCycleError",
    "DreamScopeError",
    "DreamTagAliasRecord",
    "DreamTopicRecord",
    "DreamTopicRepository",
    "DreamTopicStateChangedError",
    "MAX_REDIRECT_HOPS",
    "PENDING_ASSERT_DECISION_KEY",
    "PENDING_DECISION_KEYS",
    "PENDING_RETRACT_DECISION_KEY",
    "SCOPE_KIND_PERSONAL",
    "VALID_CUE_ORIGINS",
    "VALID_DECISION_STATUSES",
    "VALID_EDGE_RELATIONS",
    "VALID_STATEMENT_KINDS",
    "VALID_TOPIC_STATUSES",
    "acquire_dream_topic_write_lock_in_tx",
    "build_pretokenized_text",
    "cleanup_dream_topics_for_turns_in_tx",
    "create_dream_topic_repository",
    "hold_person_dream_topics_in_tx",
    "is_dream_combining_mark",
    "is_dream_word_char",
    "normalize_dream_slug",
    "purge_held_person_dream_topics_in_tx",
    "require_personal_scope",
    "restore_held_person_dream_topics_in_tx",
    "tokenize_dream_text",
]
