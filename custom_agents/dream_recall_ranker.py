"""Unified per-person in-memory Dream recall ranker (SQLite 3 + PostgreSQL 17 parity).

Invariants:
- Strict verified-person isolation: every lookup requires ``scope_kind == 'personal'``
  and a non-empty ``owner_scope_key``; indexes are keyed by
  ``(team_id, 'personal', owner_scope_key)``.
- Generation-guarded invalidation: every rank call checks the 1-row
  ``dream_index_version`` tuple ``(generation_id, version)``. A missing version row
  evicts any cached owner index immediately (departure hold / purge safety), and a
  changed ``generation_id`` or ``version`` triggers a deterministic cold reload.
- Bounded memory: process-wide LRU cache capped at ``max_cached_owners`` (default 32).
- Deterministic identical Top-10 across SQLite 3 and PostgreSQL 17: documents are
  indexed in canonical ``topic_id ASC`` order using ``pretokenized_text`` + anchored
  ``dream_topic_cues``, scored with Okapi BM25 and optional int8 cosine fused via
  ``z_shrunk(cosine) + 0.055 * BM25`` (Bayesian small-N shrinkage toward a neutral
  prior so small personal graphs never amplify noise or divide by zero), falling back
  gracefully to lexical-only BM25 when embeddings are absent.
- Active-Topic Suppression Guard with zero static emit cutoffs: suppresses topics
  already active in the current conversation (following redirects when needed) while
  emitting ranked candidates without an arbitrary static score floor.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import logging
import math
import threading
from typing import Optional, Protocol

from custom_agents.dream_cue_learning import cosine_similarity_int8, l2_normalize
from storage.dream_topic_repository import (
    DreamCueRecord,
    DreamDecisionRecord,
    DreamOwnerRankerSnapshot,
    DreamTopicRecord,
    DreamTopicRepository,
    SCOPE_KIND_PERSONAL,
    require_personal_scope,
    tokenize_dream_text,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_CACHED_OWNERS = 32
BM25_K1 = 1.5
BM25_B = 0.75
BM25_FUSION_WEIGHT = 0.055
BAYESIAN_PRIOR_STRENGTH = 5.0
BAYESIAN_PRIOR_MEAN = 0.0
BAYESIAN_PRIOR_STD = 0.25


class DreamEmbeddingProvider(Protocol):
    """Optional embedding provider hook (zero ML dependencies required when unset)."""

    def embed_query(self, text: str) -> Optional[Sequence[float]]: ...


@dataclass(frozen=True)
class DreamRankedTopic:
    """One ranked Dream topic candidate with transparent score breakdown."""

    topic: DreamTopicRecord
    score: float
    bm25_score: float
    cosine_score: Optional[float]
    z_shrunk_cosine: Optional[float]
    matched_cues: tuple[str, ...]
    active_decisions: tuple[DreamDecisionRecord, ...]


@dataclass(frozen=True)
class DreamRecallResult:
    """Result returned by ``DreamRecallRanker.rank``."""

    mode: str  # "hybrid" | "lexical_only"
    index_version: Optional[tuple[str, int]]
    candidates: tuple[DreamRankedTopic, ...]
    suppressed_topic_ids: tuple[str, ...]
    total_indexed_topics: int
    cache_hit: bool


@dataclass(frozen=True)
class _IndexedTopicDoc:
    topic: DreamTopicRecord
    term_weights: dict[str, float]
    cue_token_to_words: dict[str, tuple[str, ...]]
    doc_len: float
    active_decisions: tuple[DreamDecisionRecord, ...]


@dataclass(frozen=True)
class _OwnerIndexEntry:
    version_token: tuple[str, int]
    docs: tuple[_IndexedTopicDoc, ...]  # sorted canonically by (slug, title, topic_id)
    docs_by_id: dict[str, _IndexedTopicDoc]
    df_counts: dict[str, int]
    idf: dict[str, float]
    avgdl: float


def _build_owner_index(snapshot: DreamOwnerRankerSnapshot) -> _OwnerIndexEntry:
    """Compile a deterministic in-memory BM25 + int8 index from a single-read DB snapshot."""

    assert snapshot.index_version is not None
    # Sort canonically by (slug, title, topic_id) so floating-point accumulation is 100% backend-independent.
    eligible_topics = sorted(
        (t for t in snapshot.topics if t.status in {"active", "dormant"}),
        key=lambda t: (t.slug, t.title, t.topic_id),
    )
    docs: list[_IndexedTopicDoc] = []
    df_counts: dict[str, int] = {}

    for topic in eligible_topics:
        tf: dict[str, float] = {}
        pretok = str(topic.pretokenized_text or "").strip()
        base_tokens = pretok.split() if pretok else tokenize_dream_text(f"{topic.title} {topic.summary_text}")
        for tok in base_tokens:
            tf[tok] = tf.get(tok, 0.0) + 1.0

        cue_token_map: dict[str, set[str]] = {}
        topic_cues: Sequence[DreamCueRecord] = snapshot.cues_by_topic.get(topic.topic_id, ())
        for cue in sorted(topic_cues, key=lambda c: (c.cue_word, c.cue_id)):
            cw = str(cue.cue_word or "").strip().casefold()
            if not cw:
                continue
            w = max(0.0, float(cue.weight if cue.weight is not None else 1.0))
            if w <= 0.0:
                continue
            # Tokenize cues through the exact same tokenizer used for queries (so CJK/Korean/Thai cues match!).
            cue_toks = tuple(dict.fromkeys(tokenize_dream_text(cw))) or (cw,)
            per_tok_w = w / float(len(cue_toks))
            for ctok in cue_toks:
                tf[ctok] = tf.get(ctok, 0.0) + per_tok_w
                cue_token_map.setdefault(ctok, set()).add(cw)

        for tok in tf:
            df_counts[tok] = df_counts.get(tok, 0) + 1

        doc_len = sum(tf[k] for k in sorted(tf))
        active_decs = tuple(
            d
            for d in snapshot.decisions_by_topic.get(topic.topic_id, ())
            if d.statement_kind == "assert" and d.status == "active"
        )
        docs.append(
            _IndexedTopicDoc(
                topic=topic,
                term_weights=tf,
                cue_token_to_words={k: tuple(sorted(v)) for k, v in cue_token_map.items()},
                doc_len=doc_len,
                active_decisions=active_decs,
            )
        )

    n_docs = len(docs)
    avgdl = (sum(d.doc_len for d in docs) / float(n_docs)) if n_docs > 0 else 1.0
    if avgdl <= 0.0:
        avgdl = 1.0
    idf: dict[str, float] = {}
    for tok in sorted(df_counts):
        df = float(df_counts[tok])
        # Non-negative Lucene BM25 IDF stays smooth and positive even at N=1.
        idf[tok] = math.log(1.0 + (float(n_docs) - df + 0.5) / (df + 0.5))

    return _OwnerIndexEntry(
        version_token=snapshot.index_version.token,
        docs=tuple(docs),
        docs_by_id={d.topic.topic_id: d for d in docs},
        df_counts=df_counts,
        idf=idf,
        avgdl=avgdl,
    )


def _score_bm25(doc: _IndexedTopicDoc, query_tokens: Sequence[str], idf: dict[str, float], avgdl: float) -> float:
    if not query_tokens or doc.doc_len <= 0.0:
        return 0.0
    total = 0.0
    denom_base = BM25_K1 * (1.0 - BM25_B + BM25_B * (doc.doc_len / avgdl))
    for tok in query_tokens:
        tf = doc.term_weights.get(tok, 0.0)
        if tf <= 0.0:
            continue
        tok_idf = idf.get(tok, 0.0)
        if tok_idf <= 0.0:
            continue
        total += tok_idf * (tf * (BM25_K1 + 1.0)) / (tf + denom_base)
    return total


def _bayesian_shrunk_z_scores(ordered_cosines: Sequence[tuple[str, float]]) -> dict[str, float]:
    """Apply Empirical-Bayes small-N shrinkage toward a neutral prior before computing z-scores.

    Shrinks sample mean and variance toward ``(BAYESIAN_PRIOR_MEAN, BAYESIAN_PRIOR_STD^2)``
    with prior weight ``BAYESIAN_PRIOR_STRENGTH`` so small-N personal topic sets (N=1..5)
    neither divide by zero nor inflate tiny cosine noise into extreme +-1 z-scores.
    """

    if not ordered_cosines:
        return {}
    n = float(len(ordered_cosines))
    mu_hat = sum(val for _tid, val in ordered_cosines) / n
    var_hat = sum((val - mu_hat) ** 2 for _tid, val in ordered_cosines) / n

    m0 = BAYESIAN_PRIOR_STRENGTH
    prior_var = BAYESIAN_PRIOR_STD * BAYESIAN_PRIOR_STD
    mu_shrunk = (n * mu_hat + m0 * BAYESIAN_PRIOR_MEAN) / (n + m0)
    var_shrunk = (n * var_hat + m0 * prior_var) / (n + m0)
    std_shrunk = math.sqrt(max(var_shrunk, 1e-6))

    return {tid: (val - mu_shrunk) / std_shrunk for tid, val in ordered_cosines}


class DreamRecallRanker:
    """Thread-safe bounded-LRU per-person ranker backed by ``DreamTopicRepository``."""

    def __init__(
        self,
        repository: DreamTopicRepository,
        *,
        max_cached_owners: int = DEFAULT_MAX_CACHED_OWNERS,
        embedding_provider: Optional[DreamEmbeddingProvider] = None,
        logger_: Optional[logging.Logger] = None,
    ) -> None:
        self._repo = repository
        self._max_cached_owners = max(1, int(max_cached_owners or DEFAULT_MAX_CACHED_OWNERS))
        self._embedding_provider = embedding_provider
        self._logger = logger_ or logger
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, str, str], _OwnerIndexEntry] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._evictions = 0

    @property
    def max_cached_owners(self) -> int:
        return self._max_cached_owners

    @property
    def cached_owner_count(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def cached_owners(self) -> tuple[tuple[str, str, str], ...]:
        with self._lock:
            return tuple(self._cache.keys())

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "cached_owners": len(self._cache),
                "max_cached_owners": self._max_cached_owners,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "evictions": self._evictions,
            }

    def evict_owner(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> bool:
        """Immediately evict one owner's cached in-memory index (on edit, delete, or departure)."""

        key = require_personal_scope(team_id, owner_scope_key, scope_kind=scope_kind)
        with self._lock:
            removed = self._cache.pop(key, None) is not None
            if removed:
                self._evictions += 1
            return removed

    def clear(self) -> None:
        with self._lock:
            self._evictions += len(self._cache)
            self._cache.clear()

    def get_owner_term_doc_freq(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> dict[str, int]:
        """Return per-term document counts across one owner's indexed topics for rare cue selection."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        entry, _hit = self._get_or_load_index(
            team_id=clean_team,
            scope_kind=clean_scope,
            owner_scope_key=clean_owner,
        )
        return dict(entry.df_counts) if entry is not None else {}

    def _get_or_load_index(
        self,
        *,
        team_id: str,
        scope_kind: str,
        owner_scope_key: str,
    ) -> tuple[Optional[_OwnerIndexEntry], bool]:
        """Validate ``(generation_id, version)`` for the target and all cached owners in one query."""

        key = (team_id, scope_kind, owner_scope_key)
        with self._lock:
            cached_keys = list(self._cache.keys())
        keys_to_check = [key, *(k for k in cached_keys if k != key)]
        live_versions = self._repo.get_index_versions_batch(keys=keys_to_check)

        # Sweep stale or removed owners immediately (works across processes on departure/purge).
        with self._lock:
            for cached_key in list(self._cache.keys()):
                live_tok = live_versions.get(cached_key)
                if live_tok is None or self._cache[cached_key].version_token != live_tok:
                    self._cache.pop(cached_key, None)
                    self._evictions += 1

        live_token = live_versions.get(key)
        if live_token is None:
            return None, False

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached.version_token == live_token:
                self._cache.move_to_end(key)
                self._cache_hits += 1
                return cached, True

        # Cold load outside the LRU lock so slow DB reads never block other owners.
        snapshot = self._repo.load_owner_ranker_snapshot(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            scope_kind=scope_kind,
        )
        if snapshot.index_version is None:
            with self._lock:
                if self._cache.pop(key, None) is not None:
                    self._evictions += 1
            return None, False

        entry = _build_owner_index(snapshot)
        with self._lock:
            self._cache_misses += 1
            existing = self._cache.get(key)
            # Guard against a slow cold load overwriting a newer version already cached by another thread.
            if existing is not None:
                ex_gen, ex_ver = existing.version_token
                new_gen, new_ver = entry.version_token
                if ex_gen == new_gen and ex_ver > new_ver:
                    self._cache.move_to_end(key)
                    return existing, True
                self._cache.move_to_end(key)
            self._cache[key] = entry
            while len(self._cache) > self._max_cached_owners:
                self._cache.popitem(last=False)
                self._evictions += 1
        return entry, False

    def _resolve_suppressed_ids(
        self,
        *,
        team_id: str,
        scope_kind: str,
        owner_scope_key: str,
        active_topic_ids: Sequence[str],
        entry: _OwnerIndexEntry,
    ) -> set[str]:
        suppressed: set[str] = set()
        for raw_tid in active_topic_ids or ():
            tid = str(raw_tid or "").strip()
            if not tid:
                continue
            if tid in entry.docs_by_id:
                suppressed.add(tid)
                continue
            resolved, _hops = self._repo.resolve_topic_id(
                team_id=team_id,
                owner_scope_key=owner_scope_key,
                topic_id=tid,
                scope_kind=scope_kind,
            )
            if resolved:
                suppressed.add(resolved)
        return suppressed

    def _resolve_query_unit_embedding(
        self,
        query: str,
        query_embedding: Optional[Sequence[float]],
    ) -> Optional[tuple[float, ...]]:
        raw = query_embedding
        if raw is None and self._embedding_provider is not None and str(query or "").strip():
            try:
                raw = self._embedding_provider.embed_query(query)
            except Exception:
                self._logger.warning(
                    "Dream embedding provider failed for query; falling back to lexical-only BM25.",
                    exc_info=True,
                )
                return None
        if raw is None:
            return None
        try:
            return l2_normalize(raw)
        except ValueError:
            self._logger.warning("Dream query embedding was empty or invalid; falling back to lexical-only BM25.")
            return None

    def rank(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        query: str,
        limit: int = 10,
        active_topic_ids: Sequence[str] = (),
        query_embedding: Optional[Sequence[float]] = None,
        include_tainted: bool = True,
        statuses: Sequence[str] = ("active", "dormant"),
        scope_kind: str = SCOPE_KIND_PERSONAL,
    ) -> DreamRecallResult:
        """Rank an owner's Dream topics for ``query`` with Active-Topic Suppression and no static score cutoff."""

        clean_team, clean_scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=scope_kind
        )
        safe_limit = max(1, min(int(limit or 10), 100))
        allowed_statuses = frozenset(statuses or ("active", "dormant"))

        entry, cache_hit = self._get_or_load_index(
            team_id=clean_team,
            scope_kind=clean_scope,
            owner_scope_key=clean_owner,
        )
        if entry is None or not entry.docs:
            return DreamRecallResult(
                mode="lexical_only",
                index_version=entry.version_token if entry is not None else None,
                candidates=(),
                suppressed_topic_ids=(),
                total_indexed_topics=0,
                cache_hit=cache_hit,
            )

        suppressed = self._resolve_suppressed_ids(
            team_id=clean_team,
            scope_kind=clean_scope,
            owner_scope_key=clean_owner,
            active_topic_ids=active_topic_ids,
            entry=entry,
        )
        query_tokens = tuple(dict.fromkeys(tokenize_dream_text(query)))
        query_token_set = frozenset(query_tokens)
        q_unit = self._resolve_query_unit_embedding(query, query_embedding)

        eligible_docs = [
            doc
            for doc in entry.docs
            if doc.topic.status in allowed_statuses
            and (include_tainted or not doc.topic.external_content_tainted)
            and doc.topic.topic_id not in suppressed
        ]
        if not eligible_docs:
            return DreamRecallResult(
                mode="lexical_only",
                index_version=entry.version_token,
                candidates=(),
                suppressed_topic_ids=tuple(sorted(suppressed)),
                total_indexed_topics=len(entry.docs),
                cache_hit=cache_hit,
            )

        raw_cosines: dict[str, float] = {}
        ordered_cosines: list[tuple[str, float]] = []
        if q_unit is not None:
            q_dim = len(q_unit)
            for doc in eligible_docs:
                t = doc.topic
                if (
                    t.card_embedding is not None
                    and t.card_embedding_scale is not None
                    and t.card_embedding_dim == q_dim
                ):
                    cos_sim = cosine_similarity_int8(
                        q_unit,
                        t.card_embedding,
                        t.card_embedding_scale,
                        t.card_embedding_dim,
                    )
                    raw_cosines[t.topic_id] = cos_sim
                    ordered_cosines.append((t.topic_id, cos_sim))

        # Only use hybrid cosine+BM25 fusion when EVERY eligible topic has a comparable embedding
        # of matching dimension; otherwise fall back cleanly to lexical-only BM25 so unembedded
        # topics (e.g. after cleanup/merge) are never compared on an incomparable scale.
        use_hybrid = bool(ordered_cosines) and len(ordered_cosines) == len(eligible_docs)
        z_scores = _bayesian_shrunk_z_scores(ordered_cosines) if use_hybrid else {}

        scored: list[DreamRankedTopic] = []
        for doc in eligible_docs:
            tid = doc.topic.topic_id
            bm25 = _score_bm25(doc, query_tokens, entry.idf, entry.avgdl)
            if use_hybrid:
                cos_val = raw_cosines.get(tid)
                z_val = z_scores.get(tid, 0.0)
                final_score = z_val + BM25_FUSION_WEIGHT * bm25
            else:
                if bm25 <= 0.0:
                    continue
                cos_val = None
                z_val = None
                final_score = bm25
            matched_cues = tuple(
                sorted(
                    {
                        orig_word
                        for tok in query_token_set
                        for orig_word in doc.cue_token_to_words.get(tok, ())
                    }
                )
            )
            scored.append(
                DreamRankedTopic(
                    topic=doc.topic,
                    score=final_score,
                    bm25_score=bm25,
                    cosine_score=cos_val,
                    z_shrunk_cosine=z_val,
                    matched_cues=matched_cues,
                    active_decisions=doc.active_decisions,
                )
            )

        scored.sort(
            key=lambda item: (
                -round(item.score, 12),
                -round(item.bm25_score, 12),
                -round(item.cosine_score or 0.0, 12),
                item.topic.slug,
                item.topic.title,
                item.topic.topic_id,
            )
        )
        return DreamRecallResult(
            mode="hybrid" if use_hybrid else "lexical_only",
            index_version=entry.version_token,
            candidates=tuple(scored[:safe_limit]),
            suppressed_topic_ids=tuple(sorted(suppressed)),
            total_indexed_topics=len(entry.docs),
            cache_hit=cache_hit,
        )


__all__ = [
    "BAYESIAN_PRIOR_MEAN",
    "BAYESIAN_PRIOR_STD",
    "BAYESIAN_PRIOR_STRENGTH",
    "BM25_B",
    "BM25_FUSION_WEIGHT",
    "BM25_K1",
    "DEFAULT_MAX_CACHED_OWNERS",
    "DreamEmbeddingProvider",
    "DreamRankedTopic",
    "DreamRecallRanker",
    "DreamRecallResult",
]
