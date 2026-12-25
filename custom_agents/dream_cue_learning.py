"""Closed-loop word-only cue harvesting and optional int8 embedding quantization for Dream recall.

Invariants:
- Word-only cues: harvested terms are strictly single lowercase words (no phrases,
  no spaces), redacted via ``ua_kernel.redaction.redact_text``, stripped of URLs,
  emails, paths, UUIDs, inline key/value assignments, and high-entropy secret-like
  tokens.
- Anti-poisoning: tainted text (``external_content_tainted=True``) yields zero cues.
- True deletion: zero vector blending or centroid mutation; cues live exclusively as
  episode-anchored rows in ``dream_topic_cues`` with ``(source_conversation_id,
  source_turn_index)`` so deleting an episode or turn removes its learned words cleanly.
- Zero extra ML runtime dependencies: int8 quantization and cosine similarity run in
  pure Python (with an optional NumPy fast path when already installed).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
import math
import re
import struct
from typing import Optional

from storage.dream_topic_repository import (
    DreamCueInput,
    VALID_CUE_ORIGINS,
)
from ua_kernel.redaction import redact_text

try:  # Optional acceleration only when already present in the runtime environment.
    import numpy as _np
except ImportError:  # pragma: no cover - default environment has no numpy dependency
    _np = None

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_UNIX_PATH_RE = re.compile(r"(?:^|[\s'\"(])(?:/[A-Za-z0-9._-]+){2,}")
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s'\"]+")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_INLINE_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(?:api[_-]?key|token|secret|password|passwd|pwd|bearer|auth|credential|session|private[_-]?key)\s*[:=]\s*\S+"
)
_HEX_HASH_RE = re.compile(r"\b(?:0x)?[0-9a-f]{12,}\b", re.IGNORECASE)
_CUE_WORD_RE = re.compile(r"\b[a-z][a-z0-9_-]{3,23}\b")
_TRAILING_VERSION_RE = re.compile(r"^[a-z]+(?:[-_]?[0-9]{1,3})$")
_SECRET_PREFIXES = ("sk-", "sk_", "ghp_", "gho_", "glpat-", "xox", "aiza", "akia", "eyj")

_CUE_STOPWORDS = frozenset(
    {
        "about",
        "actually",
        "after",
        "again",
        "also",
        "always",
        "answer",
        "because",
        "been",
        "before",
        "being",
        "between",
        "check",
        "conversation",
        "could",
        "current",
        "details",
        "discuss",
        "discussed",
        "doing",
        "earlier",
        "every",
        "from",
        "going",
        "great",
        "have",
        "hello",
        "here",
        "into",
        "issue",
        "just",
        "keep",
        "know",
        "last",
        "later",
        "like",
        "look",
        "make",
        "maybe",
        "more",
        "most",
        "need",
        "next",
        "note",
        "notes",
        "only",
        "other",
        "ours",
        "over",
        "please",
        "previous",
        "problem",
        "question",
        "really",
        "redacted",
        "remember",
        "same",
        "shall",
        "should",
        "since",
        "some",
        "something",
        "sounds",
        "start",
        "status",
        "still",
        "stuff",
        "such",
        "sure",
        "take",
        "tell",
        "than",
        "thank",
        "thanks",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "thread",
        "time",
        "today",
        "tomorrow",
        "topic",
        "under",
        "update",
        "using",
        "very",
        "want",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "work",
        "working",
        "would",
        "yesterday",
        "your",
    }
)


def shannon_entropy(token: str) -> float:
    """Compute per-character Shannon entropy in bits for a candidate cue token."""

    if not token:
        return 0.0
    counts = Counter(token)
    length = float(len(token))
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def is_high_entropy_or_secret_like(word: str) -> bool:
    """Return True if ``word`` looks like a credential, hash, random ID, or high-entropy token."""

    clean = str(word or "").strip().casefold()
    if not clean or len(clean) < 4 or len(clean) > 24:
        return True
    if clean.startswith(_SECRET_PREFIXES):
        return True
    if clean in {"redacted", "password", "secret", "apikey", "bearer", "token"}:
        return True
    digit_count = sum(1 for ch in clean if ch.isdigit())
    alpha_count = sum(1 for ch in clean if ch.isalpha())
    if alpha_count < 3:
        return True
    if digit_count >= 4:
        return True
    if len(clean) >= 12 and all(ch in "0123456789abcdef" for ch in clean):
        return True
    entropy = shannon_entropy(clean)
    # Mixed digit+letter random tokens (excluding simple versioned names like postgres-17 / oauth2).
    if digit_count >= 2 and len(clean) >= 8 and entropy >= 3.0 and not _TRAILING_VERSION_RE.match(clean):
        return True
    # Long all-letter gibberish/encoded chunks exceed normal English/domain-word entropy.
    if len(clean) >= 16 and entropy >= 3.6:
        return True
    # Detect frequent digit/letter alternation characteristic of random IDs/secrets.
    transitions = sum(
        1
        for a, b in zip(clean, clean[1:])
        if (a.isdigit() != b.isdigit()) and (a.isalnum() and b.isalnum())
    )
    if transitions >= 3:
        return True
    return False


def sanitize_text_for_cues(text: str) -> str:
    """Strip secrets, URLs, emails, filesystem paths, UUIDs, and hex digests before cue extraction."""

    cleaned = redact_text(str(text or ""))
    cleaned = _INLINE_SECRET_ASSIGN_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _UUID_RE.sub(" ", cleaned)
    cleaned = _UNIX_PATH_RE.sub(" ", cleaned)
    cleaned = _WIN_PATH_RE.sub(" ", cleaned)
    cleaned = _HEX_HASH_RE.sub(" ", cleaned)
    return cleaned


def harvest_word_cues(
    text: str,
    *,
    source_conversation_id: str,
    source_turn_index: int,
    origin: str = "confirmed",
    external_content_tainted: bool = False,
    existing_topic_tokens: Iterable[str] = (),
    max_cues: int = 8,
    weight: Optional[float] = None,
) -> tuple[DreamCueInput, ...]:
    """Harvest redacted, high-entropy-filtered rare single-word cues from untainted user text.

    Returns an empty tuple whenever ``external_content_tainted`` is True or source-turn
    attribution is missing.
    """

    if external_content_tainted:
        return ()
    clean_conv = str(source_conversation_id or "").strip()
    clean_turn = int(source_turn_index or 0)
    if not clean_conv or clean_turn <= 0:
        return ()
    clean_origin = str(origin or "confirmed").strip().lower()
    if clean_origin not in VALID_CUE_ORIGINS:
        raise ValueError(f"Invalid cue origin: {origin!r}")
    safe_limit = max(0, min(int(max_cues or 0), 32))
    if safe_limit == 0:
        return ()

    cue_weight = float(weight) if weight is not None else (1.5 if clean_origin == "confirmed" else 1.0)
    existing = {str(tok or "").strip().casefold() for tok in existing_topic_tokens if str(tok or "").strip()}
    sanitized = sanitize_text_for_cues(text).casefold()
    raw_words = _CUE_WORD_RE.findall(sanitized)

    candidates: set[str] = set()
    for word in raw_words:
        if word in _CUE_STOPWORDS:
            continue
        if word in existing:
            continue
        if is_high_entropy_or_secret_like(word):
            continue
        candidates.add(word)

    # Prefer longer, more specific domain vocabulary; break ties alphabetically for determinism.
    ranked = sorted(candidates, key=lambda w: (-len(w), w))[:safe_limit]
    return tuple(
        DreamCueInput(
            cue_word=word,
            origin=clean_origin,
            weight=cue_weight,
            source_conversation_id=clean_conv,
            source_turn_index=clean_turn,
        )
        for word in ranked
    )


# -- Optional int8 Embedding Quantization & Cosine Similarity ---------------------------


def l2_normalize(vector: Sequence[float]) -> tuple[float, ...]:
    """Return an L2-normalized float tuple; raises ``ValueError`` for empty or zero-norm vectors."""

    vals = [float(x) for x in vector]
    if not vals:
        raise ValueError("Embedding vector must be non-empty.")
    for val in vals:
        if not math.isfinite(val):
            raise ValueError("Embedding vector contains non-finite values.")
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 0.0:
        raise ValueError("Embedding vector must have non-zero L2 norm.")
    return tuple(v / norm for v in vals)


def quantize_embedding_int8(vector: Sequence[float]) -> tuple[bytes, float, int]:
    """L2-normalize and symmetrically quantize a float vector into signed int8 bytes + scale + dim."""

    unit = l2_normalize(vector)
    dim = len(unit)
    max_abs = max(abs(v) for v in unit)
    scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    inv_scale = 1.0 / scale
    q_vals = [max(-127, min(127, int(round(v * inv_scale)))) for v in unit]
    packed = struct.pack(f"<{dim}b", *q_vals)
    return packed, float(scale), dim


def dequantize_embedding_int8(raw: bytes, scale: float, dim: int) -> tuple[float, ...]:
    """Unpack signed int8 bytes back into scaled floats."""

    if dim <= 0 or not raw or len(raw) != dim:
        return ()
    s = float(scale)
    if not math.isfinite(s) or s <= 0.0:
        return ()
    unpacked = struct.unpack(f"<{dim}b", raw)
    return tuple(float(q) * s for q in unpacked)


def cosine_similarity_int8(
    query_unit: Sequence[float],
    doc_bytes: bytes,
    doc_scale: float,
    doc_dim: int,
) -> float:
    """Compute exact cosine similarity between an L2-normalized query vector and a stored int8 vector."""

    if doc_dim <= 0 or len(query_unit) != doc_dim or len(doc_bytes) != doc_dim:
        return 0.0
    if not math.isfinite(doc_scale) or doc_scale <= 0.0:
        return 0.0
    if _np is not None:  # pragma: no cover - optional fast path when numpy is installed
        q_arr = _np.asarray(query_unit, dtype=_np.float64)
        d_int = _np.frombuffer(doc_bytes, dtype=_np.int8).astype(_np.float64)
        d_norm = float(_np.linalg.norm(d_int))
        if d_norm <= 0.0:
            return 0.0
        cos = float(_np.dot(q_arr, d_int) / d_norm)
        return max(-1.0, min(1.0, cos))
    # Notice doc_scale cancels in cosine similarity (d = scale * q_int, ||d|| = scale * ||q_int||)!
    unpacked = struct.unpack(f"<{doc_dim}b", doc_bytes)
    dot = 0.0
    doc_norm_sq = 0.0
    for qv, dv in zip(query_unit, unpacked):
        fv = float(dv)
        dot += float(qv) * fv
        doc_norm_sq += fv * fv
    if doc_norm_sq <= 0.0:
        return 0.0
    cos = dot / math.sqrt(doc_norm_sq)
    return max(-1.0, min(1.0, cos))


__all__ = [
    "cosine_similarity_int8",
    "dequantize_embedding_int8",
    "harvest_word_cues",
    "is_high_entropy_or_secret_like",
    "l2_normalize",
    "quantize_embedding_int8",
    "sanitize_text_for_cues",
    "shannon_entropy",
]
