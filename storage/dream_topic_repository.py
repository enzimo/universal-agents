"""Dual-backend (SQLite 3 + PostgreSQL 17) repository for the bi-temporal Dream topic graph.

Stores personal longitudinal topic threads, non-contiguous conversation episodes,
bi-temporal decisions (``active`` / ``superseded`` / ``retracted``), topic edges,
tag aliases, episode-anchored word-only cues, a generation-guarded 1-row
``dream_index_version`` counter per owner, and departure hold rows.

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
- Bi-temporal timeline rule: decisions for a ``(topic_id, decision_key)`` are ordered
  chronologically by ``(valid_from_utc, source_turn_index, recorded_at_utc, decision_id)``.
  An older decision arriving later is recorded as already superseded by the next newer
  one with ``valid_until_utc >= valid_from_utc``. Deleting a superseding decision or a
  retraction recomputes the timeline, reactivating the prior surviving decision cleanly.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any, Optional

from id_generation import new_id
from storage.config import StorageSettings
from storage.conversation_repository import (
    clear_dream_consolidation_marks_for_turns_in_tx,
    clear_stored_layer2_snapshots_in_tx,
    ensure_dream_turn_columns_in_tx,
    lock_conversation_threads_for_snapshot_clear_in_tx,
    verify_and_mark_turns_dream_consolidated_in_tx,
    verify_turns_exist_for_owner_in_tx,
)
from storage.postgres_connection import DREAM_TOPIC_WRITE_LOCK_KEY
from storage.repository_base import DualBackendStore
from storage.row_codecs import utc_now_iso
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SqlDialect, pg_advisory_xact_lock, table_exists

logger = logging.getLogger(__name__)

SCOPE_KIND_PERSONAL = "personal"
VALID_TOPIC_STATUSES = frozenset({"active", "dormant", "merged", "deleted"})
VALID_DECISION_STATUSES = frozenset({"active", "superseded", "retracted"})
VALID_CUE_ORIGINS = frozenset({"dream", "confirmed"})
VALID_EDGE_RELATIONS = frozenset({"related", "depends_on", "split_from", "merged_into", "follows"})

MAX_REDIRECT_HOPS = 16
_BYTES_KEY = "$bytes"

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,31}")
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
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
    decision_key: str
    decision_text: str
    status: str
    superseded_by_decision_id: Optional[str]
    retraction_reason: Optional[str]
    retraction_source_conversation_id: str
    retraction_source_turn_index: int
    retraction_episode_id: Optional[str]
    retraction_external_content_tainted: bool
    retraction_taint_sources: tuple[str, ...]
    retracted_at_utc: Optional[str]
    restatements: tuple[dict[str, Any], ...]
    external_content_tainted: bool
    taint_sources: tuple[str, ...]
    valid_from_utc: str
    valid_until_utc: Optional[str]
    recorded_at_utc: str
    updated_at_utc: str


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
    episode_id: Optional[str]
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
    """Decision write specification passed to atomic episode commit or record_decision."""

    decision_key: str
    decision_text: str
    action: str = "active"  # active | supersede | retract
    retraction_reason: Optional[str] = None
    source_conversation_id: str = ""
    source_turn_index: int = 0
    external_content_tainted: bool = False
    taint_sources: tuple[str, ...] = ()
    valid_from_utc: Optional[str] = None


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
    cue_count: int = 0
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


def normalize_dream_slug(value: str, *, fallback: str = "topic") -> str:
    """Normalize a topic slug or decision key to lowercase ASCII kebab/snake tokens."""

    cleaned = _SLUG_CLEAN_RE.sub("-", str(value or "").strip().casefold()).strip("-")
    if not cleaned:
        return fallback
    return cleaned[:64]


def tokenize_dream_text(text: str) -> list[str]:
    """Deterministic lowercase lexical tokenizer shared by pretokenized index text and BM25."""

    raw = str(text or "").casefold()
    if not raw.strip():
        return []
    return [tok for tok in _TOKEN_RE.findall(raw) if tok not in _DREAM_STOPWORDS]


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


def _clean_str_tuple(values: Sequence[Any], *, max_items: int = 64) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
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
        vals = _clean_str_tuple(raw.get(key) or (), max_items=64)
        if vals:
            out[key] = list(vals)
    return out


def _merge_linked_records(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for key in ("conversation_ids", "objective_ids", "kb_page_ids", "artifact_ids", "schedule_ids"):
        combined = _clean_str_tuple(
            [*(base.get(key) or ()), *(extra.get(key) or ())],
            max_items=64,
        )
        if combined:
            merged[key] = list(combined)
    return merged


def _compute_effective_decision_taint(
    *,
    origin_tainted: bool,
    origin_sources: Sequence[str],
    retraction_tainted: bool,
    retraction_sources: Sequence[str],
    restatements: Sequence[Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    eff_tainted = bool(origin_tainted) or bool(retraction_tainted)
    all_sources: list[str] = []
    if origin_tainted:
        all_sources.extend(origin_sources)
    if retraction_tainted:
        all_sources.extend(retraction_sources)
    for item in restatements:
        if bool(item.get("external_content_tainted")):
            eff_tainted = True
            all_sources.extend(str(s) for s in (item.get("taint_sources") or ()))
    if not eff_tainted:
        return False, []
    return True, list(_clean_str_tuple(all_sources, max_items=64))


def _row_to_topic(row: Any) -> DreamTopicRecord:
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
    )


def _row_to_decision(row: Any) -> DreamDecisionRecord:
    raw_restatements = _json_loads(row["restatements_json"], [])
    restatements = tuple(item for item in raw_restatements if isinstance(item, dict))
    return DreamDecisionRecord(
        decision_id=str(row["decision_id"]),
        topic_id=str(row["topic_id"]),
        episode_id=str(row["episode_id"]) if row["episode_id"] else None,
        team_id=str(row["team_id"]),
        scope_kind=str(row["scope_kind"]),
        owner_scope_key=str(row["owner_scope_key"]),
        source_conversation_id=str(row["source_conversation_id"] or ""),
        source_turn_index=int(row["source_turn_index"] or 0),
        decision_key=str(row["decision_key"]),
        decision_text=str(row["decision_text"]),
        status=str(row["status"]),
        superseded_by_decision_id=(
            str(row["superseded_by_decision_id"]) if row["superseded_by_decision_id"] else None
        ),
        retraction_reason=str(row["retraction_reason"]) if row["retraction_reason"] else None,
        retraction_source_conversation_id=str(row["retraction_source_conversation_id"] or ""),
        retraction_source_turn_index=int(row["retraction_source_turn_index"] or 0),
        retraction_episode_id=str(row["retraction_episode_id"]) if row["retraction_episode_id"] else None,
        retraction_external_content_tainted=bool(row["retraction_external_content_tainted"]),
        retraction_taint_sources=tuple(
            str(x) for x in (_json_loads(row["retraction_taint_sources_json"], []) or [])
        ),
        retracted_at_utc=str(row["retracted_at_utc"]) if row["retracted_at_utc"] else None,
        restatements=restatements,
        external_content_tainted=bool(row["external_content_tainted"]),
        taint_sources=tuple(str(x) for x in (_json_loads(row["taint_sources_json"], []) or [])),
        valid_from_utc=str(row["valid_from_utc"]),
        valid_until_utc=str(row["valid_until_utc"]) if row["valid_until_utc"] else None,
        recorded_at_utc=str(row["recorded_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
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
        episode_id=str(row["episode_id"]) if row["episode_id"] else None,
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
) -> None:
    """Recompute chronological ``status``, ``superseded_by_decision_id``, and ``valid_until_utc``.

    Guarantees ``valid_until_utc >= valid_from_utc`` on every row, prevents older
    decisions from replacing newer ones, and cleanly reactivates a prior decision
    when a superseding decision or retraction is deleted during history cleanup.
    """

    b = dialect.bind
    rows = conn.execute(
        f"""
        SELECT decision_id, valid_from_utc, source_turn_index, recorded_at_utc, retracted_at_utc
        FROM dream_topic_decisions
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
          AND decision_key = {b}
        ORDER BY valid_from_utc ASC, source_turn_index ASC, recorded_at_utc ASC, decision_id ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key, decision_key),
    ).fetchall()
    if not rows:
        return
    for idx, row in enumerate(rows):
        dec_id = str(row["decision_id"])
        valid_from = str(row["valid_from_utc"])
        retracted_at = str(row["retracted_at_utc"] or "").strip()
        if retracted_at:
            status = "retracted"
            sup_by = None
            valid_until: Optional[str] = max(valid_from, retracted_at)
        elif idx + 1 < len(rows):
            nxt = rows[idx + 1]
            status = "superseded"
            sup_by = str(nxt["decision_id"])
            valid_until = max(valid_from, str(nxt["valid_from_utc"]))
        else:
            status = "active"
            sup_by = None
            valid_until = None
        conn.execute(
            f"""
            UPDATE dream_topic_decisions
            SET status = {b},
                superseded_by_decision_id = {b},
                valid_until_utc = {b},
                updated_at_utc = {b}
            WHERE decision_id = {b}
            """,
            (status, sup_by, valid_until, now_ts, dec_id),
        )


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
          AND status = 'active'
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
) -> tuple[bool, int, int, int, int]:
    """Rebuild one topic strictly from surviving intact episodes, or delete it and its redirects if none remain.

    Returns ``(deleted_topic, deleted_decisions, deleted_cues, deleted_aliases, deleted_edges)``.
    """

    b = dialect.bind
    ep_rows = conn.execute(
        f"""
        SELECT episode_id, conversation_id, episode_title, episode_summary, open_loops_json,
               tags_json, citations_json, external_content_tainted, taint_sources_json,
               started_at_utc, ended_at_utc
        FROM dream_topic_episodes
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        ORDER BY ended_at_utc ASC, episode_id ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchall()

    if not ep_rows:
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
        # Delete any merged redirect rows pointing at this deleted target topic.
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
        )

    summaries: list[str] = []
    open_loops: list[str] = []
    tags: list[str] = []
    taint_sources: list[str] = []
    tainted = False
    linked: dict[str, list[str]] = {}
    rebuilt_title = ""
    first_seen = str(ep_rows[0]["started_at_utc"])
    last_active = str(ep_rows[-1]["ended_at_utc"])

    for ep in ep_rows:
        ep_title = str(ep["episode_title"] or "").strip()
        if ep_title:
            rebuilt_title = ep_title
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

    surviving_tags = list(_clean_str_tuple(tags, max_items=32))
    surviving_loops = list(_clean_str_tuple(open_loops, max_items=24))
    surviving_taint_sources = list(_clean_str_tuple(taint_sources, max_items=64))
    if not rebuilt_title:
        if surviving_tags:
            rebuilt_title = surviving_tags[0].replace("-", " ").replace("_", " ").title()
        elif summaries:
            rebuilt_title = summaries[-1][:80].strip()
        else:
            rebuilt_title = f"Topic {topic_id[-8:]}"
    rebuilt_slug = normalize_dream_slug(rebuilt_title, fallback=normalize_dream_slug(topic_id))

    surviving_ep_ids = {str(ep["episode_id"]) for ep in ep_rows}
    surviving_tag_set = {t.casefold() for t in surviving_tags}
    alias_rows = conn.execute(
        f"""
        SELECT alias_tag, canonical_tag, episode_id
        FROM dream_tag_aliases
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchall()
    deleted_aliases = 0
    kept_aliases: list[str] = []
    for arow in alias_rows:
        a_ep = str(arow["episode_id"] or "").strip()
        a_canon = str(arow["canonical_tag"] or "").strip().casefold()
        if (a_ep and a_ep not in surviving_ep_ids) or (a_canon and surviving_tag_set and a_canon not in surviving_tag_set):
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

    # Include ALL surviving decisions when recomputing taint, and active ones in summary/pretokenized text.
    dec_rows = conn.execute(
        f"""
        SELECT status, decision_text, external_content_tainted, taint_sources_json
        FROM dream_topic_decisions
        WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
        ORDER BY valid_from_utc ASC, decision_id ASC
        """,
        (topic_id, team_id, scope_kind, owner_scope_key),
    ).fetchall()
    active_decision_texts: list[str] = []
    for drow in dec_rows:
        if str(drow["status"]) == "active":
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

    summary_parts = list(summaries[-6:])
    if active_decision_texts:
        summary_parts.append("Decisions: " + "; ".join(active_decision_texts[-4:]))
    rebuilt_summary = " | ".join(part for part in summary_parts if part)[:1200]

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
    return False, 0, 0, deleted_aliases, 0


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
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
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
                    decision_key TEXT NOT NULL,
                    decision_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by_decision_id TEXT,
                    retraction_reason TEXT,
                    retraction_source_conversation_id TEXT NOT NULL DEFAULT '',
                    retraction_source_turn_index INTEGER NOT NULL DEFAULT 0,
                    retraction_episode_id TEXT,
                    retraction_external_content_tainted INTEGER NOT NULL DEFAULT 0,
                    retraction_taint_sources_json TEXT NOT NULL DEFAULT '[]',
                    retracted_at_utc TEXT,
                    restatements_json TEXT NOT NULL DEFAULT '[]',
                    origin_external_content_tainted INTEGER NOT NULL DEFAULT 0,
                    origin_taint_sources_json TEXT NOT NULL DEFAULT '[]',
                    external_content_tainted INTEGER NOT NULL DEFAULT 0,
                    taint_sources_json TEXT NOT NULL DEFAULT '[]',
                    valid_from_utc TEXT NOT NULL,
                    valid_until_utc TEXT,
                    recorded_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_decisions_topic_status "
                "ON dream_topic_decisions(topic_id, status, valid_from_utc)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_decisions_source "
                "ON dream_topic_decisions(team_id, scope_kind, owner_scope_key, source_conversation_id, source_turn_index)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dream_topic_decisions_retraction_source "
                "ON dream_topic_decisions(team_id, scope_kind, owner_scope_key, retraction_source_conversation_id, retraction_source_turn_index)"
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
                    episode_id TEXT,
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
                ORDER BY valid_from_utc ASC, decision_id ASC
                """,
                (clean_team, clean_scope, clean_owner),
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

    # -- Topic CRUD & Redirect Resolution -----------------------------------------------

    def create_topic(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        title: str,
        slug: Optional[str] = None,
        status: str = "active",
        summary_text: str = "",
        open_loops: Sequence[str] = (),
        tags: Sequence[str] = (),
        linked_records: Optional[Mapping[str, Any]] = None,
        external_content_tainted: bool = False,
        taint_sources: Sequence[str] = (),
        activation_score: float = 1.0,
        card_embedding: Optional[bytes] = None,
        card_embedding_scale: Optional[float] = None,
        card_embedding_dim: Optional[int] = None,
        expected_index_version: Optional[tuple[str, int]] = None,
        now_utc: Optional[str] = None,
        topic_id: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> DreamTopicRecord:
        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        if status not in VALID_TOPIC_STATUSES:
            raise ValueError(f"Invalid topic status: {status!r}")
        clean_title = str(title or "").strip()
        if not clean_title:
            raise ValueError("Topic title must be non-empty.")
        clean_slug = normalize_dream_slug(slug or clean_title)
        clean_tags = _clean_str_tuple(tags, max_items=32)
        clean_loops = _clean_str_tuple(open_loops, max_items=24)
        clean_linked = _normalize_linked_records(linked_records)
        clean_taint = _clean_str_tuple(taint_sources, max_items=64) if external_content_tainted else ()
        ts = now_utc or utc_now_iso()
        resolved_id = str(topic_id or "").strip() or new_id("dtopic")
        pretok = build_pretokenized_text(
            title=clean_title,
            slug=clean_slug,
            tags=clean_tags,
            summary_text=summary_text,
        )
        b = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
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
            seq = _next_epoch_inserted_seq_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner
            )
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
                    {b}, {b}, {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, NULL,
                    {b}, 0, 0, {b},
                    {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b}
                )
                """,
                (
                    resolved_id,
                    clean_team,
                    clean_scope,
                    clean_owner,
                    clean_slug,
                    clean_title,
                    status,
                    str(summary_text or ""),
                    _json_dumps(list(clean_loops)),
                    _json_dumps(list(clean_tags)),
                    _json_dumps(clean_linked),
                    1 if external_content_tainted else 0,
                    _json_dumps(list(clean_taint)),
                    float(activation_score),
                    0 if summary_text else 1,
                    ts if summary_text else None,
                    ts,
                    ts,
                    seq,
                    pretok,
                    card_embedding,
                    float(card_embedding_scale) if card_embedding_scale is not None else None,
                    int(card_embedding_dim) if card_embedding_dim is not None else None,
                    ts,
                    ts,
                ),
            )
            _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )
            row = conn.execute(
                f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}",
                (resolved_id,),
            ).fetchone()
            conn.commit()
        return _row_to_topic(row)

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

    def list_topics(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        statuses: Sequence[str] = ("active", "dormant"),
        include_tainted: bool = True,
        limit: int = 100,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[DreamTopicRecord]:
        """List an owner's topics ordered stably by ``(epoch_inserted_seq ASC, topic_id ASC)``."""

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
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM dream_topic_threads
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND status IN ({marks}){taint_clause}
                ORDER BY epoch_inserted_seq ASC, topic_id ASC
                LIMIT {b}
                """,
                (clean_team, clean_scope, clean_owner, *valid_statuses, safe_limit),
            ).fetchall()
        return [_row_to_topic(r) for r in rows]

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
        """Update topic metadata with optimistic-concurrency version guard for derived text/embeddings."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        if status is not None and status not in VALID_TOPIC_STATUSES:
            raise ValueError(f"Invalid topic status: {status!r}")
        if (summary_text is not None or card_embedding is not ...) and expected_index_version is None:
            raise ValueError(
                "expected_index_version=(generation_id, version) is required when updating summary_text or card_embedding."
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
        b = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn, self.dialect, owner_canonical_user_id=clean_owner
            )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)
            src_id, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                topic_id=source_topic_id,
            )
            dst_id, _ = _resolve_topic_id_in_tx(
                conn,
                self.dialect,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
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

            # Collapse any existing redirects targeting src_id so redirect depth stays 1.
            conn.execute(
                f"""
                UPDATE dream_topic_threads
                SET merged_into_topic_id = {b}, updated_at_utc = {b}
                WHERE merged_into_topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (dst_id, ts, src_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"UPDATE dream_topic_episodes SET topic_id = {b}, updated_at_utc = {b} WHERE topic_id = {b}",
                (dst_id, ts, src_id),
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
                (dst_id, ts, src_id),
            )
            for dkey in sorted(src_dec_keys):
                _recompute_decision_timeline_in_tx(
                    conn,
                    self.dialect,
                    topic_id=dst_id,
                    team_id=clean_team,
                    scope_kind=clean_scope,
                    owner_scope_key=clean_owner,
                    decision_key=dkey,
                    now_ts=ts,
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
                f"UPDATE dream_tag_aliases SET topic_id = {b}, updated_at_utc = {b} WHERE topic_id = {b}",
                (dst_id, ts, src_id),
            )
            conn.execute(
                f"UPDATE dream_topic_edges SET src_topic_id = {b}, updated_at_utc = {b} WHERE src_topic_id = {b} AND dst_topic_id != {b}",
                (dst_id, ts, src_id, dst_id),
            )
            conn.execute(
                f"UPDATE dream_topic_edges SET dst_topic_id = {b}, updated_at_utc = {b} WHERE dst_topic_id = {b} AND src_topic_id != {b}",
                (dst_id, ts, src_id, dst_id),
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
            first_seen = min(dst.first_seen_at_utc, src.first_seen_at_utc)
            last_active = max(dst.last_active_at_utc, src.last_active_at_utc)

            # Reduce source row to a pure blank redirect stub so zero deleted text can linger on it.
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
                    updated_at_utc = {b}
                WHERE topic_id = {b}
                """,
                (dst_id, ts, src_id),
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
                    first_seen,
                    last_active,
                    ts,
                    dst_id,
                ),
            )
            _refresh_topic_pretokenized_in_tx(
                conn,
                self.dialect,
                topic_id=dst_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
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
            out_row = conn.execute(
                f"SELECT * FROM dream_topic_threads WHERE topic_id = {b}",
                (dst_id,),
            ).fetchone()
            conn.commit()
        return _row_to_topic(out_row)

    def delete_topic(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_id: str,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> bool:
        """Permanently delete a topic, its redirect stubs, and all dependent rows; rebake Layer 2."""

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
            existing = conn.execute(
                f"""
                SELECT topic_id FROM dream_topic_threads
                WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (topic_id, clean_team, clean_scope, clean_owner),
            ).fetchone()
            if existing is None:
                conn.commit()
                return False
            conn.execute(
                f"DELETE FROM dream_topic_cues WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (topic_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"DELETE FROM dream_topic_decisions WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (topic_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"DELETE FROM dream_topic_episodes WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (topic_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"DELETE FROM dream_tag_aliases WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (topic_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"""
                DELETE FROM dream_topic_edges
                WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND (src_topic_id = {b} OR dst_topic_id = {b})
                """,
                (clean_team, clean_scope, clean_owner, topic_id, topic_id),
            )
            conn.execute(
                f"""
                DELETE FROM dream_topic_threads
                WHERE merged_into_topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                """,
                (topic_id, clean_team, clean_scope, clean_owner),
            )
            conn.execute(
                f"DELETE FROM dream_topic_threads WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}",
                (topic_id, clean_team, clean_scope, clean_owner),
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
        now_ts: str,
    ) -> tuple[list[str], bool]:
        """Apply chronological active/supersede/retract mutations in-tx; returns ``(decision_ids, had_retraction)``."""

        b = self.dialect.bind
        written_ids: list[str] = []
        had_retraction = False
        touched_keys: set[str] = set()

        for item in decisions:
            action = str(item.action or "active").strip().lower()
            d_key = normalize_dream_slug(item.decision_key, fallback="decision")
            d_text = str(item.decision_text or "").strip()
            valid_from = item.valid_from_utc or now_ts
            src_conv = str(item.source_conversation_id or "").strip()
            src_turn = int(item.source_turn_index or 0)
            if not src_conv or src_turn <= 0:
                raise ValueError("Decision mutation requires non-empty source_conversation_id and source_turn_index > 0.")
            d_tainted = bool(item.external_content_tainted)
            d_sources = list(_clean_str_tuple(item.taint_sources, max_items=32)) if d_tainted else []

            existing_rows = conn.execute(
                f"""
                SELECT *
                FROM dream_topic_decisions
                WHERE topic_id = {b} AND team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                  AND decision_key = {b}
                ORDER BY valid_from_utc ASC, source_turn_index ASC, recorded_at_utc ASC, decision_id ASC
                """,
                (topic_id, team_id, scope_kind, owner_scope_key, d_key),
            ).fetchall()

            if action == "retract":
                # Retract ONLY the decision that was actually valid at (valid_from, src_turn).
                target_row = None
                for idx, erow in enumerate(existing_rows):
                    e_pos = (str(erow["valid_from_utc"]), int(erow["source_turn_index"] or 0))
                    if e_pos > (valid_from, src_turn):
                        break
                    # Check whether a subsequent decision superseded this one before valid_from.
                    if idx + 1 < len(existing_rows):
                        nxt = existing_rows[idx + 1]
                        nxt_pos = (str(nxt["valid_from_utc"]), int(nxt["source_turn_index"] or 0))
                        if nxt_pos <= (valid_from, src_turn):
                            continue
                    target_row = erow
                if target_row is None:
                    continue
                origin_tainted = bool(target_row["origin_external_content_tainted"])
                origin_sources = [str(s) for s in (_json_loads(target_row["origin_taint_sources_json"], []) or [])]
                restatements = [x for x in (_json_loads(target_row["restatements_json"], []) or []) if isinstance(x, dict)]
                eff_tainted, eff_sources = _compute_effective_decision_taint(
                    origin_tainted=origin_tainted,
                    origin_sources=origin_sources,
                    retraction_tainted=d_tainted,
                    retraction_sources=d_sources,
                    restatements=restatements,
                )
                conn.execute(
                    f"""
                    UPDATE dream_topic_decisions
                    SET retraction_reason = {b},
                        retraction_source_conversation_id = {b},
                        retraction_source_turn_index = {b},
                        retraction_episode_id = {b},
                        retraction_external_content_tainted = {b},
                        retraction_taint_sources_json = {b},
                        retracted_at_utc = {b},
                        external_content_tainted = {b},
                        taint_sources_json = {b},
                        updated_at_utc = {b}
                    WHERE decision_id = {b}
                    """,
                    (
                        item.retraction_reason or d_text or "retracted",
                        src_conv,
                        src_turn,
                        episode_id,
                        1 if d_tainted else 0,
                        _json_dumps(d_sources),
                        valid_from,
                        1 if eff_tainted else 0,
                        _json_dumps(eff_sources),
                        now_ts,
                        target_row["decision_id"],
                    ),
                )
                written_ids.append(str(target_row["decision_id"]))
                touched_keys.add(d_key)
                had_retraction = True
                continue

            if not d_text:
                continue

            # Check whether the decision valid immediately at/before (valid_from, src_turn) is an exact
            # non-retracted restatement; if so, record this turn as a restatement source instead of dropping it.
            predecessor = None
            for erow in existing_rows:
                e_pos = (str(erow["valid_from_utc"]), int(erow["source_turn_index"] or 0))
                if e_pos <= (valid_from, src_turn):
                    predecessor = erow
                else:
                    break

            if (
                action == "active"
                and predecessor is not None
                and not str(predecessor["retracted_at_utc"] or "").strip()
                and str(predecessor["decision_text"] or "").strip().casefold() == d_text.casefold()
            ):
                restatements = [
                    x for x in (_json_loads(predecessor["restatements_json"], []) or []) if isinstance(x, dict)
                ]
                already_present = (
                    str(predecessor["source_conversation_id"] or "") == src_conv
                    and int(predecessor["source_turn_index"] or 0) == src_turn
                ) or any(
                    str(r.get("conversation_id") or "") == src_conv and int(r.get("turn_index") or 0) == src_turn
                    for r in restatements
                )
                if not already_present:
                    restatements.append(
                        {
                            "conversation_id": src_conv,
                            "turn_index": src_turn,
                            "episode_id": episode_id,
                            "valid_from_utc": valid_from,
                            "external_content_tainted": d_tainted,
                            "taint_sources": d_sources,
                        }
                    )
                    eff_tainted, eff_sources = _compute_effective_decision_taint(
                        origin_tainted=bool(predecessor["origin_external_content_tainted"]),
                        origin_sources=[
                            str(s) for s in (_json_loads(predecessor["origin_taint_sources_json"], []) or [])
                        ],
                        retraction_tainted=bool(predecessor["retraction_external_content_tainted"]),
                        retraction_sources=[
                            str(s) for s in (_json_loads(predecessor["retraction_taint_sources_json"], []) or [])
                        ],
                        restatements=restatements,
                    )
                    conn.execute(
                        f"""
                        UPDATE dream_topic_decisions
                        SET restatements_json = {b},
                            external_content_tainted = {b},
                            taint_sources_json = {b},
                            updated_at_utc = {b}
                        WHERE decision_id = {b}
                        """,
                        (
                            _json_dumps(restatements),
                            1 if eff_tainted else 0,
                            _json_dumps(eff_sources),
                            now_ts,
                            predecessor["decision_id"],
                        ),
                    )
                written_ids.append(str(predecessor["decision_id"]))
                continue

            new_dec_id = new_id("ddec")
            conn.execute(
                f"""
                INSERT INTO dream_topic_decisions (
                    decision_id, topic_id, episode_id, team_id, scope_kind, owner_scope_key,
                    source_conversation_id, source_turn_index, decision_key, decision_text,
                    status, superseded_by_decision_id, retraction_reason,
                    retraction_source_conversation_id, retraction_source_turn_index,
                    retraction_episode_id, retraction_external_content_tainted,
                    retraction_taint_sources_json, retracted_at_utc, restatements_json,
                    origin_external_content_tainted, origin_taint_sources_json,
                    external_content_tainted, taint_sources_json,
                    valid_from_utc, valid_until_utc, recorded_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    'active', NULL, NULL,
                    '', 0,
                    NULL, 0,
                    '[]', NULL, '[]',
                    {b}, {b},
                    {b}, {b},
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
                    d_key,
                    d_text,
                    1 if d_tainted else 0,
                    _json_dumps(d_sources),
                    1 if d_tainted else 0,
                    _json_dumps(d_sources),
                    valid_from,
                    now_ts,
                    now_ts,
                ),
            )
            written_ids.append(new_dec_id)
            touched_keys.add(d_key)

        for dkey in sorted(touched_keys):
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
        return written_ids, had_retraction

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
        """Atomically verify source turns and version guard, attach episode, apply decisions/cues, and mark turns.

        Lock order: ``conversation_threads`` (owner + all referenced source conversations, ordered ASC)
        -> ``DREAM_TOPIC_WRITE_LOCK_KEY`` -> ``dream_*`` writes + ``conversation_task_links`` mark +
        optional ``conversation_context_epochs`` snapshot invalidation.
        """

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

        # Fail-closed validation of source turn attribution on every cue and decision.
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
            lock_conversation_threads_for_snapshot_clear_in_tx(
                conn,
                self.dialect,
                conversation_ids=all_conv_ids,
                owner_canonical_user_id=clean_owner,
                match_any_scope=True,
            )
            acquire_dream_topic_write_lock_in_tx(conn, self.dialect)

            # Optimistic concurrency guard: abort cleanly if any edit/cleanup/merge happened since read.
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

            # Resolve existing target topic fail-closed if caller named a topic_id.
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
                # Deduplicate concurrent creators of the same slug under the dream lock.
                init_title_probe = str(create_title or episode_title or "").strip() or "topic"
                init_slug_probe = normalize_dream_slug(create_slug or init_title_probe)
                slug_row = conn.execute(
                    f"""
                    SELECT *
                    FROM dream_topic_threads
                    WHERE team_id = {b} AND scope_kind = {b} AND owner_scope_key = {b}
                      AND slug = {b} AND status IN ('active', 'dormant')
                    ORDER BY epoch_inserted_seq ASC, topic_id ASC
                    LIMIT 1
                    """,
                    (clean_team, clean_scope, clean_owner, init_slug_probe),
                ).fetchone()
                if slug_row is not None:
                    existing_topic = _row_to_topic(slug_row)
                    resolved_topic_id = existing_topic.topic_id

            # Verify extra cue/decision source turns (if any reference turns outside clean_turns) exist for owner.
            if extra_source_turns:
                ext_ok, ext_reason = verify_turns_exist_for_owner_in_tx(
                    conn,
                    self.dialect,
                    team_id=clean_team,
                    owner_canonical_user_id=clean_owner,
                    source_turns=extra_source_turns,
                )
                if not ext_ok:
                    conn.rollback()
                    return DreamEpisodeCommitResult(committed=False, reason=ext_reason)

            # Atomically verify and mark episode source turns consolidated.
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

            if existing_topic is None:
                resolved_topic_id = new_id("dtopic")
                init_title = str(create_title or episode_title or "").strip() or f"Topic {resolved_topic_id[-8:]}"
                init_slug = normalize_dream_slug(create_slug or init_title)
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
                    open_loops_json, tags_json, citations_json,
                    external_content_tainted, taint_sources_json,
                    started_at_utc, ended_at_utc, created_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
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

            decision_ids, had_retraction = self._apply_decision_mutations_in_tx(
                conn,
                topic_id=resolved_topic_id,
                episode_id=episode_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                decisions=decisions,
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
                        episode_id = EXCLUDED.episode_id,
                        updated_at_utc = EXCLUDED.updated_at_utc
                    """,
                    (clean_team, clean_scope, clean_owner, a_norm, c_norm, resolved_topic_id, episode_id, ts, ts),
                )

            final_tainted = (
                prior_tainted
                or external_content_tainted
                or any(d.external_content_tainted for d in decisions)
            )
            if existing_topic is not None:
                merged_loops = list(_clean_str_tuple([*existing_topic.open_loops, *clean_loops], max_items=24))
                merged_tags = list(_clean_str_tuple([*existing_topic.tags, *clean_tags], max_items=32))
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
            ver = _bump_index_version_in_tx(
                conn, self.dialect, team_id=clean_team, scope_kind=clean_scope, owner_scope_key=clean_owner, now_ts=ts
            )

            newly_tainted = (not prior_tainted) and final_tainted and (existing_topic is not None)
            layer2_invalidated = False
            if had_retraction or newly_tainted:
                reason_str = "dream_decision_retracted" if had_retraction else "dream_topic_tainted"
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
            cue_count=cue_count,
            layer2_invalidated=layer2_invalidated,
            index_version=ver,
        )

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
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM dream_topic_episodes
                WHERE {' AND '.join(clauses)}
                ORDER BY ended_at_utc ASC, episode_id ASC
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
        """Record a source-turn-verified active, superseding, or retracting decision."""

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
            src_ok, src_reason = verify_turns_exist_for_owner_in_tx(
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
            ids, had_retraction = self._apply_decision_mutations_in_tx(
                conn,
                topic_id=resolved_id,
                episode_id=episode_id,
                team_id=clean_team,
                scope_kind=clean_scope,
                owner_scope_key=clean_owner,
                decisions=[decision],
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
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[DreamDecisionRecord]:
        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        valid_statuses = [s for s in statuses if s in VALID_DECISION_STATUSES]
        if not valid_statuses:
            return []
        b = self.dialect.bind
        marks = ", ".join(b for _ in valid_statuses)
        clauses = [
            f"team_id = {b}",
            f"scope_kind = {b}",
            f"owner_scope_key = {b}",
            f"status IN ({marks})",
        ]
        params: list[Any] = [clean_team, clean_scope, clean_owner, *valid_statuses]
        if topic_id:
            clauses.append(f"topic_id = {b}")
            params.append(str(topic_id).strip())
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM dream_topic_decisions
                WHERE {' AND '.join(clauses)}
                ORDER BY valid_from_utc ASC, decision_id ASC
                """,
                tuple(params),
            ).fetchall()
        return [_row_to_decision(r) for r in rows]

    def list_retracted_or_superseded_decisions(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_ids: Optional[Sequence[str]] = None,
        limit: int = 20,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> list[DreamDecisionRecord]:
        """Read retraction/supersession tripwires directly from ``dream_topic_decisions``."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        b = self.dialect.bind
        clauses = [
            f"team_id = {b}",
            f"scope_kind = {b}",
            f"owner_scope_key = {b}",
            "status IN ('superseded', 'retracted')",
        ]
        params: list[Any] = [clean_team, clean_scope, clean_owner]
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
                ORDER BY COALESCE(valid_until_utc, updated_at_utc) DESC, decision_id ASC
                LIMIT {b}
                """,
                (*params, safe_limit),
            ).fetchall()
        return [_row_to_decision(r) for r in rows]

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
            # Canonical lock order: conversation_threads first, then DREAM_TOPIC_WRITE_LOCK_KEY.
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
        topic_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        now_utc: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> DreamTagAliasRecord:
        """Upsert a tag alias strictly for topics/episodes owned by ``(team_id, owner_scope_key)``."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        a_norm = normalize_dream_slug(alias_tag, fallback="")
        c_norm = normalize_dream_slug(canonical_tag, fallback="")
        if not a_norm or not c_norm:
            raise ValueError("alias_tag and canonical_tag must be non-empty.")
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
            clean_ep = str(episode_id or "").strip() or None
            if clean_ep is not None:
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
                if resolved_tid is None:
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
            if resolved_tid:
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

    # 1. Delete cues sourced from deleted turns in conversation_id (covers dragged-thread cues too).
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
    invalidated_episode_ids: set[str] = set()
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
                invalidated_episode_ids.add(str(erow["episode_id"]))
                affected_topics.add(str(erow["topic_id"]))
                for t in turns:
                    if t > cutoff:
                        surviving_turns_to_unmark.add(t)

    # 3. Clean up decision retractions, restatements, and primary sources anchored to deleted turns/episodes.
    if table_exists(conn, dialect, "dream_topic_decisions"):
        owner_decisions = conn.execute(
            f"""
            SELECT * FROM dream_topic_decisions
            WHERE team_id = {b} AND scope_kind = 'personal' AND owner_scope_key = {b}
            """,
            (clean_team, clean_person),
        ).fetchall()
        for drow in owner_decisions:
            dec_id = str(drow["decision_id"])
            tid = str(drow["topic_id"])
            dkey = str(drow["decision_key"])
            d_src_conv = str(drow["source_conversation_id"] or "")
            d_src_turn = int(drow["source_turn_index"] or 0)
            d_ep = str(drow["episode_id"] or "")
            r_src_conv = str(drow["retraction_source_conversation_id"] or "")
            r_src_turn = int(drow["retraction_source_turn_index"] or 0)
            r_ep = str(drow["retraction_episode_id"] or "")

            primary_deleted = (
                (d_src_conv == clean_conv and 0 < d_src_turn <= cutoff)
                or (d_ep != "" and d_ep in invalidated_episode_ids)
            )
            retraction_deleted = (
                (r_src_conv == clean_conv and 0 < r_src_turn <= cutoff)
                or (r_ep != "" and r_ep in invalidated_episode_ids)
            )
            raw_restatements = [
                x for x in (_json_loads(drow["restatements_json"], []) or []) if isinstance(x, dict)
            ]
            surviving_restatements = [
                r
                for r in raw_restatements
                if not (
                    (str(r.get("conversation_id") or "") == clean_conv and 0 < int(r.get("turn_index") or 0) <= cutoff)
                    or (str(r.get("episode_id") or "") in invalidated_episode_ids)
                )
            ]
            restatements_changed = len(surviving_restatements) != len(raw_restatements)

            if not (primary_deleted or retraction_deleted or restatements_changed):
                continue

            affected_topics.add(tid)
            timelines_to_recompute.add((tid, dkey))

            if primary_deleted and not surviving_restatements:
                cur = conn.execute(
                    f"DELETE FROM dream_topic_decisions WHERE decision_id = {b}",
                    (dec_id,),
                )
                deleted_decisions += max(0, int(cur.rowcount or 0))
                continue

            # Compute updated primary fields (promoting earliest surviving restatement if primary was deleted).
            if primary_deleted:
                surviving_restatements.sort(
                    key=lambda r: (str(r.get("valid_from_utc") or ""), int(r.get("turn_index") or 0))
                )
                promoted = surviving_restatements.pop(0)
                new_src_conv = str(promoted.get("conversation_id") or "")
                new_src_turn = int(promoted.get("turn_index") or 0)
                new_ep = str(promoted.get("episode_id") or "") or None
                new_valid_from = str(promoted.get("valid_from_utc") or drow["valid_from_utc"])
                new_origin_tainted = bool(promoted.get("external_content_tainted"))
                new_origin_sources = [str(s) for s in (promoted.get("taint_sources") or ())]
            else:
                new_src_conv = d_src_conv
                new_src_turn = d_src_turn
                new_ep = d_ep or None
                new_valid_from = str(drow["valid_from_utc"])
                new_origin_tainted = bool(drow["origin_external_content_tainted"])
                new_origin_sources = [str(s) for s in (_json_loads(drow["origin_taint_sources_json"], []) or [])]

            if retraction_deleted:
                new_ret_reason = None
                new_ret_conv = ""
                new_ret_turn = 0
                new_ret_ep = None
                new_ret_tainted = False
                new_ret_sources: list[str] = []
                new_ret_at = None
            else:
                new_ret_reason = drow["retraction_reason"]
                new_ret_conv = r_src_conv
                new_ret_turn = r_src_turn
                new_ret_ep = r_ep or None
                new_ret_tainted = bool(drow["retraction_external_content_tainted"])
                new_ret_sources = [str(s) for s in (_json_loads(drow["retraction_taint_sources_json"], []) or [])]
                new_ret_at = drow["retracted_at_utc"]

            eff_tainted, eff_sources = _compute_effective_decision_taint(
                origin_tainted=new_origin_tainted,
                origin_sources=new_origin_sources,
                retraction_tainted=new_ret_tainted,
                retraction_sources=new_ret_sources,
                restatements=surviving_restatements,
            )
            conn.execute(
                f"""
                UPDATE dream_topic_decisions
                SET episode_id = {b},
                    source_conversation_id = {b},
                    source_turn_index = {b},
                    valid_from_utc = {b},
                    retraction_reason = {b},
                    retraction_source_conversation_id = {b},
                    retraction_source_turn_index = {b},
                    retraction_episode_id = {b},
                    retraction_external_content_tainted = {b},
                    retraction_taint_sources_json = {b},
                    retracted_at_utc = {b},
                    restatements_json = {b},
                    origin_external_content_tainted = {b},
                    origin_taint_sources_json = {b},
                    external_content_tainted = {b},
                    taint_sources_json = {b},
                    updated_at_utc = {b}
                WHERE decision_id = {b}
                """,
                (
                    new_ep,
                    new_src_conv,
                    new_src_turn,
                    new_valid_from,
                    new_ret_reason,
                    new_ret_conv,
                    new_ret_turn,
                    new_ret_ep,
                    1 if new_ret_tainted else 0,
                    _json_dumps(new_ret_sources),
                    new_ret_at,
                    _json_dumps(surviving_restatements),
                    1 if new_origin_tainted else 0,
                    _json_dumps(new_origin_sources),
                    1 if eff_tainted else 0,
                    _json_dumps(eff_sources),
                    ts,
                    dec_id,
                ),
            )

    # 4. Delete invalidated episodes and their anchored cues/aliases, and unmark surviving turns.
    for ep_id in sorted(invalidated_episode_ids):
        if table_exists(conn, dialect, "dream_topic_cues"):
            cur = conn.execute(f"DELETE FROM dream_topic_cues WHERE episode_id = {b}", (ep_id,))
            deleted_cues += max(0, int(cur.rowcount or 0))
        if table_exists(conn, dialect, "dream_tag_aliases"):
            cur = conn.execute(f"DELETE FROM dream_tag_aliases WHERE episode_id = {b}", (ep_id,))
            deleted_aliases += max(0, int(cur.rowcount or 0))
        cur = conn.execute(f"DELETE FROM dream_topic_episodes WHERE episode_id = {b}", (ep_id,))
        deleted_episodes += max(0, int(cur.rowcount or 0))

    if surviving_turns_to_unmark:
        unmarked_turns += clear_dream_consolidation_marks_for_turns_in_tx(
            conn,
            dialect,
            conversation_id=clean_conv,
            turn_indices=sorted(surviving_turns_to_unmark),
        )

    # 5. Recompute affected decision timelines before rebuilding topics.
    for tid, dkey in sorted(timelines_to_recompute):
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
    for tid in sorted(affected_topics):
        was_deleted, d_dec, d_cue, d_alias, d_edge = _rebuild_topic_from_intact_episodes_in_tx(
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
        if was_deleted:
            deleted_topics += 1
        else:
            rebuilt_topics += 1

    snapshots_cleared = 0
    if affected_topics or deleted_cues or deleted_decisions or deleted_episodes:
        _bump_index_version_in_tx(
            conn,
            dialect,
            team_id=clean_team,
            scope_kind=SCOPE_KIND_PERSONAL,
            owner_scope_key=clean_person,
            now_ts=ts,
        )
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
                    created_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b}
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
                ),
            )
            restored += max(0, int(cur.rowcount or 0))
        elif table == "dream_topic_episodes" and table_exists(conn, dialect, "dream_topic_episodes"):
            cur = conn.execute(
                f"""
                INSERT INTO dream_topic_episodes (
                    episode_id, topic_id, team_id, scope_kind, owner_scope_key,
                    conversation_id, turn_indices_json, episode_title, episode_summary,
                    open_loops_json, tags_json, citations_json,
                    external_content_tainted, taint_sources_json,
                    started_at_utc, ended_at_utc, created_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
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
                    source_conversation_id, source_turn_index, decision_key, decision_text,
                    status, superseded_by_decision_id, retraction_reason,
                    retraction_source_conversation_id, retraction_source_turn_index,
                    retraction_episode_id, retraction_external_content_tainted,
                    retraction_taint_sources_json, retracted_at_utc, restatements_json,
                    origin_external_content_tainted, origin_taint_sources_json,
                    external_content_tainted, taint_sources_json,
                    valid_from_utc, valid_until_utc, recorded_at_utc, updated_at_utc
                ) VALUES (
                    {b}, {b}, {b}, {b}, {b}, {b},
                    {b}, {b}, {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b},
                    {b}, {b},
                    {b}, {b},
                    {b}, {b}, {b}, {b}
                ) ON CONFLICT DO NOTHING
                """,
                (
                    data.get("decision_id"), data.get("topic_id"), data.get("episode_id"),
                    data.get("team_id"), data.get("scope_kind", "personal"), data.get("owner_scope_key"),
                    data.get("source_conversation_id", ""), data.get("source_turn_index", 0),
                    data.get("decision_key"), data.get("decision_text"), data.get("status", "active"),
                    data.get("superseded_by_decision_id"), data.get("retraction_reason"),
                    data.get("retraction_source_conversation_id", ""), data.get("retraction_source_turn_index", 0),
                    data.get("retraction_episode_id"), data.get("retraction_external_content_tainted", 0),
                    data.get("retraction_taint_sources_json", "[]"), data.get("retracted_at_utc"),
                    data.get("restatements_json", "[]"),
                    data.get("origin_external_content_tainted", data.get("external_content_tainted", 0)),
                    data.get("origin_taint_sources_json", data.get("taint_sources_json", "[]")),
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
                    data.get("episode_id"), data.get("created_at_utc"), data.get("updated_at_utc"),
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
    "SCOPE_KIND_PERSONAL",
    "VALID_CUE_ORIGINS",
    "VALID_DECISION_STATUSES",
    "VALID_EDGE_RELATIONS",
    "VALID_TOPIC_STATUSES",
    "acquire_dream_topic_write_lock_in_tx",
    "build_pretokenized_text",
    "cleanup_dream_topics_for_turns_in_tx",
    "create_dream_topic_repository",
    "hold_person_dream_topics_in_tx",
    "normalize_dream_slug",
    "purge_held_person_dream_topics_in_tx",
    "require_personal_scope",
    "restore_held_person_dream_topics_in_tx",
    "tokenize_dream_text",
]
