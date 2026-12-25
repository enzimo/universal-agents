"""Closed-loop word-only cue harvesting and optional int8 embedding quantization for Dream recall.

Invariants:
- Word-only cues: harvested terms are strictly single lowercase Unicode words (no phrases,
  no spaces), redacted via ``ua_kernel.redaction.redact_text``, stripped of secret phrases,
  URLs, emails, paths, UUIDs, inline assignments, and high-entropy or mixed-case random
  chunks evaluated in their original case BEFORE any punctuation splitting.
- Rarity-ranked selection: candidates are filtered against common everyday words and ranked
  by rarity across the person's existing topics (document frequency ascending, then length
  descending, then lexical tie-break) so distinctive domain words survive rather than
  filler words.
- Anti-poisoning: tainted text (``external_content_tainted=True``) yields zero cues.
- True deletion: zero vector blending or centroid mutation; cues live exclusively as
  episode-anchored rows in ``dream_topic_cues`` with ``(source_conversation_id,
  source_turn_index)`` so deleting an episode or turn removes its learned words cleanly.
- Zero extra ML runtime dependencies: int8 quantization and cosine similarity run in
  pure Python (with an optional NumPy fast path when already installed).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import math
import re
import struct
from typing import Optional
import unicodedata

from storage.dream_topic_repository import (
    DreamCueInput,
    VALID_CUE_ORIGINS,
    is_dream_combining_mark,
    is_dream_word_char,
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
# Shared secret label vocabulary (allows prefixes/suffixes such as DB_PASSWORD, MYSQL_ROOT_PASSWORD,
# OPENAI_API_KEY, client_secret, passcode, auth_token) used consistently by redaction, cue harvesting,
# and decision key filtering.
_SECRET_LABEL_PATTERN = (
    r"(?:[A-Za-z0-9_-]*(?:api(?:[_-]|\s+)?key|access(?:[_-]|\s+)?key|private(?:[_-]|\s+)?key|"
    r"signing(?:[_-]|\s+)?key|encryption(?:[_-]|\s+)?key|master(?:[_-]|\s+)?key|secret(?:[_-]|\s+)?key|"
    r"client(?:[_-]|\s+)?secret|pass(?:[_-]|\s+)?phrase|passcode|password|passwd|pwd|secret|"
    r"credential|credentials|bearer(?:[_-]|\s+)?token|bearer|auth(?:[_-]|\s+)?(?:token|key|header)|"
    r"session(?:[_-]|\s+)?(?:id|token|key|secret))[A-Za-z0-9_-]*|"
    r"(?:[A-Za-z0-9_-]*[_-])?token(?:[_-](?:value|secret|key|id|str|hash))?)"
)
_SECRET_KEY_NAME_RE = re.compile(rf"(?i)^{_SECRET_LABEL_PATTERN}$")
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|(?:\n\s*\n)|$)"
)
_URI_USERINFO_PASSWORD_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9+.-]*://[^\s:@/]+):([^\s@/]+)@"
)
_CURL_USER_CRED_RE = re.compile(
    r"(?i)(--user|-u)\s+(?:(['\"])[^'\":\n]+:[^'\"\n]+\2|[^\s:'\"]+:[^\s'\"]+)"
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)\bauthorization\s*[:=]\s*(?:bearer|basic|token|digest|apikey)?\s*\S+"
)
_BEARER_VALUE_RE = re.compile(r"(?i)\bbearer\s+(?!\[REDACTED\])\S+")
_PASSPHRASE_LINE_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])[A-Za-z0-9_-]*pass(?:[_-]|\s+)?phrase[A-Za-z0-9_-]*"
    r"(?:\s+(?:for|of|on)\s+(?:(?:the|our|my|a|an)\s+)?([A-Za-z0-9._-]+))?"
    r"\s*(?:[:=]|(?:(?:is|was)\s+now|(?:was\s+)?changed\s+to|(?:was\s+)?set\s+to|"
    r"(?:was\s+)?updated\s+to|should\s+be|will\s+be|must\s+be|is|was|equals)\s*[:=]?)"
    r"[ \t]*[^\n]+"
)
_PASSPHRASE_LEAD_LINE_RE = re.compile(
    r"(?i)[A-Za-z0-9_-]*pass(?:[_-]|\s+)?phrase[A-Za-z0-9_-]*\s*(?:[:=]|is|was)?\s*$"
)
_USE_VAL_AS_SECRET_RE = re.compile(
    rf"(?i)\b(?:use|set|put|enter|type|try|with)\s+['\"]?\S+['\"]?\s+as\s+(?:(?:the|our|my|a|an)\s+)?{_SECRET_LABEL_PATTERN}\b"
)
_INLINE_SECRET_ASSIGN_RE = re.compile(
    rf"(?i)(?<![A-Za-z0-9_]){_SECRET_LABEL_PATTERN}\s*[:=]\s*['\"]?\S+['\"]?"
)
_SECRET_PHRASE_RE = re.compile(
    rf"(?i)(?<![A-Za-z0-9_]){_SECRET_LABEL_PATTERN}\b"
    r"(?:\s+(?:for|of|on)\s+(?:(?:the|our|my|a|an)\s+)?([A-Za-z0-9._-]+))?"
    r"\s+(?:(?:is|was)\s+now|(?:was\s+)?changed\s+to|(?:was\s+)?set\s+to|(?:was\s+)?updated\s+to|should\s+be|will\s+be|must\s+be|is|was|are|equals)"
    r"\s*[:=]?\s*['\"]?\S+['\"]?"
)
_SECRET_DIRECT_ADJ_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:[A-Za-z0-9_-]*(?:pass(?:[_-]|\s+)?phrase|passcode|password|passwd|pwd|secret)[A-Za-z0-9_-]*|"
    r"(?:[A-Za-z0-9_-]*[_-])?token)\s+['\"]?"
    r"(?!(?:for|of|on|in|is|was|are|should|will|must|to|with|from|policy|rotation|reset|hash|manager|store|vault|"
    r"check|change|changed|update|updated|set|rule|rules|bucket|limit|count|budget|rate|format|header|file|key|"
    r"type|scope|refresh|expiry|expiration|revocation|validation|verification|exchange|auth|authentication|login|and|or|not|the|a|an)\b)"
    r"\S+['\"]?"
)
_SECRET_CONTEXT_RE = re.compile(
    rf"(?i)(?<![A-Za-z0-9_]){_SECRET_LABEL_PATTERN}\b"
)
_LINE_ENDS_WITH_SECRET_LEAD_RE = re.compile(
    rf"(?i)(?:(?<![A-Za-z0-9_]){_SECRET_LABEL_PATTERN}\b\s*(?:[:=]|is|was|should\s+be|will\s+be)?|[:=])\s*$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?:[.!?]+(?:\s+|$)|\n+)")
_HEX_HASH_RE = re.compile(r"\b(?:0x)?[0-9a-f]{12,}\b", re.IGNORECASE)
_TRAILING_VERSION_RE = re.compile(r"^[a-z]+(?:[-_]?[0-9]{1,3})$")
_SECRET_PREFIXES = ("sk-", "sk_", "ghp_", "gho_", "glpat-", "xox", "aiza", "akia", "eyj")
_BASE64_TOKEN_RE = re.compile(r"^[A-Za-z0-9+/=_-]+$")
_DOTTED_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2,}$")
_PLAIN_ASCII_WORD_RE = re.compile(r"^(?:[a-z]+|[A-Z]+|[A-Z][a-z]+(?:[A-Z][a-z]+|[A-Z]{2,5})?)$")
_OUTER_PUNCT = "\"'`()[]{}<>.,;:!?"

_COMMON_STOPWORDS = frozenset(
    {
        "about", "actually", "after", "afternoon", "again", "against", "almost", "already",
        "also", "alternative", "although", "always", "another", "answer", "anything", "anywhere",
        "application", "approach", "around", "because", "become", "becomes", "before", "beginning",
        "behavior", "behind", "being", "believe", "below", "between", "business", "calendar",
        "cannot", "category", "certain", "certainly", "change", "changed", "changes", "check",
        "checking", "clear", "clearly", "come", "coming", "common", "communication", "company",
        "compare", "complete", "completed", "complicated", "concerning", "configuration", "confirm",
        "confirmed", "consider", "continue", "conversation", "could", "create", "created", "current",
        "currently", "customer", "customers", "decision", "decisions", "default", "definitely",
        "delete", "deleted", "describe", "detail", "details", "development", "different", "direct",
        "discuss", "discussed", "discussion", "document", "documentation", "doing", "during",
        "earlier", "easily", "either", "enable", "enabled", "enough", "ensure", "environment",
        "especially", "evening", "every", "everybody", "everyone", "everything", "everywhere",
        "exactly", "example", "existing", "expect", "expected", "experience", "explain", "explanation",
        "feature", "feedback", "figure", "finally", "finish", "finished", "first", "follow",
        "following", "format", "forward", "found", "friday", "from", "general", "generally",
        "getting", "given", "going", "great", "handle", "happen", "happened", "have", "having",
        "hello", "helpful", "here", "however", "identify", "ignore", "immediately", "impact",
        "implementation", "important", "improve", "include", "including", "increase", "information",
        "instead", "interest", "internal", "into", "investigate", "involve", "issue", "issues",
        "just", "keep", "keeping", "know", "knowing", "large", "last", "later", "least", "length",
        "letter", "like", "likely", "little", "long", "look", "looking", "make", "making", "manage",
        "management", "many", "matter", "maybe", "meaning", "mention", "mentioned", "message",
        "messages", "method", "might", "minute", "minutes", "missing", "moment", "monday", "month",
        "more", "morning", "most", "mostly", "much", "must", "myself", "need", "needed", "neither",
        "never", "next", "normal", "note", "notes", "nothing", "notice", "number", "object",
        "obviously", "office", "often", "only", "operations", "option", "options", "order",
        "organization", "original", "other", "others", "otherwise", "ours", "outside", "over",
        "overall", "particular", "people", "percent", "performance", "perhaps", "period", "person",
        "personal", "phrase", "picture", "place", "plan", "planning", "please", "point", "points",
        "policy", "position", "possible", "possibly", "practice", "prefer", "prepare", "present",
        "pretty", "prevent", "previous", "previously", "primary", "priority", "private", "probably",
        "problem", "problems", "process", "produce", "product", "project", "projects", "proper",
        "provide", "public", "purpose", "quality", "question", "questions", "quickly", "quite",
        "rather", "really", "reason", "receive", "recent", "recently", "recommendation", "record",
        "records", "redacted", "reduce", "refer", "reference", "regarding", "regular", "related",
        "release", "remain", "remember", "remind", "remove", "removed", "repeat", "replace",
        "report", "request", "require", "required", "requirements", "research", "resolve", "resolved",
        "resource", "respect", "respond", "response", "result", "results", "return", "review",
        "reviewed", "right", "running", "same", "sample", "saturday", "schedule", "search", "second",
        "section", "secure", "security", "seem", "seems", "select", "selected", "sending", "separate",
        "series", "serious", "service", "services", "session", "setting", "settings", "several",
        "shall", "shared", "short", "should", "show", "showing", "similar", "simple", "simply",
        "since", "single", "situation", "slightly", "small", "smaller", "solution", "some",
        "somebody", "someone", "something", "sometimes", "somewhere", "sounds", "source", "special",
        "specific", "standard", "start", "started", "starting", "statement", "status", "still",
        "storage", "strategy", "strong", "structure", "stuff", "subject", "submit", "success",
        "such", "suggestion", "summary", "sunday", "support", "suppose", "sure", "switch", "system",
        "systems", "take", "taking", "talk", "talking", "target", "tell", "testing", "than", "thank",
        "thanks", "that", "their", "them", "then", "there", "therefore", "these", "they", "thing",
        "things", "think", "thinking", "this", "those", "though", "thought", "thread", "three",
        "through", "thursday", "time", "today", "together", "tomorrow", "topic", "towards",
        "tracking", "trying", "tuesday", "typical", "unable", "under", "understand", "understanding",
        "unless", "unlike", "until", "update", "updated", "updates", "upload", "useful", "using",
        "usually", "validate", "value", "values", "various", "verify", "version", "versus", "very",
        "waiting", "want", "wanted", "warning", "wednesday", "week", "weekly", "welcome", "well",
        "were", "what", "whatever", "when", "whenever", "where", "whereas", "whether", "which",
        "while", "whole", "whose", "will", "with", "within", "without", "work", "worked", "worker",
        "working", "would", "writing", "written", "year", "yesterday", "your", "yourself",
    }
)


def shannon_entropy(token: str) -> float:
    """Compute per-character Shannon entropy in bits for a candidate cue token."""

    if not token:
        return 0.0
    counts = Counter(token)
    length = float(len(token))
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_nonspaced_script_char(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x3040 <= code <= 0x30FF)
        or (0x3400 <= code <= 0x4DBF)
        or (0x4E00 <= code <= 0x9FFF)
        or (0xAC00 <= code <= 0xD7AF)
        or (0x0E00 <= code <= 0x0E7F)
    )


def _case_transitions(chunk: str) -> int:
    return sum(
        1
        for a, b in zip(chunk, chunk[1:])
        if a.isalpha() and b.isalpha() and a.isupper() != b.isupper()
    )


def _digit_alpha_transitions(chunk: str) -> int:
    return sum(
        1
        for a, b in zip(chunk, chunk[1:])
        if (a.isdigit() != b.isdigit()) and (a.isalnum() and b.isalnum())
    )


def _is_plain_word_piece(piece: str) -> bool:
    """Return True if a slash-separated piece is a plain word (e.g. 'Kubernetes', 'PostgreSQL', 'nginx')."""

    if not piece or len(piece) < 2 or len(piece) > 24:
        return False
    if any(ch.isdigit() for ch in piece):
        return False
    if piece.isascii():
        return bool(_PLAIN_ASCII_WORD_RE.match(piece))
    return all(ch.isalpha() or is_dream_combining_mark(ch) for ch in piece)


def _is_secret_or_random_chunk(chunk: str) -> bool:
    """Inspect a whole whitespace-delimited chunk in original case BEFORE splitting on '/', '+', '.'."""

    if not chunk:
        return True
    lower = chunk.casefold()
    if lower.startswith(_SECRET_PREFIXES):
        return True
    if "://" in chunk or "@" in chunk or chunk.startswith(("/", "~/", "\\")):
        return True

    # Allow ordinary slash-separated word pairs such as 'nginx/envoy', 'Kubernetes/Terraform', 'PostgreSQL/MySQL'.
    if "/" in chunk and "+" not in chunk and "=" not in chunk:
        pieces = chunk.split("/")
        if 2 <= len(pieces) <= 4 and all(_is_plain_word_piece(p) for p in pieces):
            return False

    has_upper = any(c.isupper() for c in chunk)
    has_lower = any(c.islower() for c in chunk)
    has_digit = any(c.isdigit() for c in chunk)
    case_swaps = _case_transitions(chunk)
    da_swaps = _digit_alpha_transitions(chunk)
    ent = shannon_entropy(chunk)

    # Random mixed-case chunks (e.g. AWS keys, Base64 fragments, random tokens) have >= 4 case transitions.
    if case_swaps >= 4:
        return True
    # Base64 / AWS secret key shape with '/' or '+' or trailing '=' padding: drop whole chunk before splitting!
    has_b64_symbol = ("/" in chunk) or ("+" in chunk) or chunk.endswith("=")
    if has_b64_symbol and _BASE64_TOKEN_RE.match(chunk):
        if len(chunk) >= 16 and (
            (has_upper and has_lower)
            or (has_digit and (has_upper or has_lower))
            or ent >= 3.8
        ):
            return True
    # Dotted JWT / signed token shape (header.payload.signature): drop whole chunk before splitting!
    if _DOTTED_TOKEN_RE.match(chunk) and len(chunk) >= 18:
        if (has_upper and has_lower) or has_digit or ent >= 3.6:
            return True
    # High-entropy mixed digit+letter random tokens of length >= 10.
    if len(chunk) >= 10 and da_swaps >= 3:
        return True
    if len(chunk) >= 12 and has_upper and has_lower and has_digit and ent >= 3.2:
        return True
    return False


def is_high_entropy_or_secret_like(word: str) -> bool:
    """Return True if a single normalized word looks like a credential, hash, or random ID."""

    clean = unicodedata.normalize("NFKC", str(word or "")).strip().casefold()
    if not clean:
        return True
    has_nonspaced = any(_is_nonspaced_script_char(c) for c in clean)
    has_combining = any(is_dream_combining_mark(c) for c in clean)
    min_len = 2 if (has_nonspaced or has_combining) else 4
    if len(clean) < min_len or len(clean) > 24:
        return True
    if clean.startswith(_SECRET_PREFIXES):
        return True
    if clean in {"redacted", "password", "passphrase", "secret", "apikey", "bearer", "token"}:
        return True
    digit_count = sum(1 for ch in clean if ch.isdigit())
    alpha_or_mark_count = sum(1 for ch in clean if ch.isalpha() or is_dream_combining_mark(ch))
    if not (has_nonspaced or has_combining) and alpha_or_mark_count < 3:
        return True
    if digit_count >= 4:
        return True
    if len(clean) >= 12 and all(ch in "0123456789abcdef" for ch in clean):
        return True
    entropy = shannon_entropy(clean)
    if digit_count >= 2 and len(clean) >= 8 and entropy >= 3.0 and not _TRAILING_VERSION_RE.match(clean):
        return True
    if not has_nonspaced and len(clean) >= 16 and entropy >= 3.6:
        return True
    if _digit_alpha_transitions(clean) >= 3:
        return True
    return False


def is_secret_key_name(key: str) -> bool:
    """Return True if a key/identifier names a credential (including prefixed/suffixed forms like DB_PASSWORD)."""

    clean = str(key or "").strip()
    if not clean:
        return False
    return bool(_SECRET_KEY_NAME_RE.match(clean))


def redact_dream_text(text: str) -> str:
    """Redact credentials, prefixed env vars, URI passwords, PEM blocks, Bearer/curl creds, and passphrases.

    Preserves readable structure, line breaks, and non-secret prose for Dream titles,
    summaries, decisions, open loops, embeddings, and learned cues while replacing secret
    values with ``[REDACTED]``.
    """

    raw = str(text or "")
    if not raw:
        return ""
    cleaned = _PEM_PRIVATE_KEY_RE.sub(" [REDACTED] ", raw)
    cleaned = redact_text(cleaned)
    cleaned = _URI_USERINFO_PASSWORD_RE.sub(r"\1:[REDACTED]@", cleaned)
    cleaned = _CURL_USER_CRED_RE.sub(r"\1 [REDACTED]", cleaned)
    cleaned = _AUTH_HEADER_RE.sub(" [REDACTED] ", cleaned)
    cleaned = _BEARER_VALUE_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _PASSPHRASE_LINE_RE.sub(
        lambda m: f" {m.group(1)} [REDACTED]" if m.group(1) else " [REDACTED]",
        cleaned,
    )
    cleaned = _USE_VAL_AS_SECRET_RE.sub(" [REDACTED] ", cleaned)
    cleaned = _SECRET_PHRASE_RE.sub(
        lambda m: f" {m.group(1)} [REDACTED] " if m.group(1) else " [REDACTED] ",
        cleaned,
    )
    cleaned = _INLINE_SECRET_ASSIGN_RE.sub(" [REDACTED] ", cleaned)
    cleaned = _SECRET_DIRECT_ADJ_RE.sub(" [REDACTED] ", cleaned)

    # Also redact standalone secret-shaped chunks (AWS Base64 keys, dotted JWTs, high-entropy keys)
    # and values on the line immediately following a secret-label or passphrase-label header.
    redacted_lines: list[str] = []
    carry_secret_next_line = False
    carry_passphrase_next_line = False
    for line in cleaned.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            redacted_lines.append("")
            continue
        if carry_passphrase_next_line:
            redacted_lines.append("[REDACTED]")
            carry_passphrase_next_line = False
            carry_secret_next_line = False
            continue
        raw_tokens = line.split()
        out_tokens: list[str] = []
        for idx, raw_tok in enumerate(raw_tokens):
            core = raw_tok.strip(_OUTER_PUNCT)
            if idx == 0 and carry_secret_next_line and core and core != "[REDACTED]":
                out_tokens.append("[REDACTED]")
                carry_secret_next_line = False
                continue
            if (
                core
                and core != "[REDACTED]"
                and "://" not in core
                and "@" not in core
                and not core.startswith(("/", "~/", "obj:", "kb:", "sched:"))
            ):
                if "=" in core and not core.endswith("="):
                    lhs, rhs = core.split("=", 1)
                    if is_secret_key_name(lhs) or (rhs and _is_secret_or_random_chunk(rhs.strip(_OUTER_PUNCT))):
                        out_tokens.append("[REDACTED]")
                        continue
                elif _is_secret_or_random_chunk(core):
                    out_tokens.append("[REDACTED]")
                    continue
            out_tokens.append(raw_tok)
        carry_passphrase_next_line = bool(_PASSPHRASE_LEAD_LINE_RE.search(stripped_line))
        carry_secret_next_line = bool(
            not carry_passphrase_next_line
            and _SECRET_CONTEXT_RE.search(stripped_line)
            and _LINE_ENDS_WITH_SECRET_LEAD_RE.search(stripped_line)
        )
        redacted_lines.append(" ".join(out_tokens))
    return "\n".join(redacted_lines)


def sanitize_text_for_cues(text: str) -> str:
    """Apply full Dream credential redaction, then strip URLs, emails, paths, UUIDs, and hex digests."""

    cleaned = redact_dream_text(str(text or ""))
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _UUID_RE.sub(" ", cleaned)
    cleaned = _UNIX_PATH_RE.sub(" ", cleaned)
    cleaned = _WIN_PATH_RE.sub(" ", cleaned)
    cleaned = _HEX_HASH_RE.sub(" ", cleaned)
    return cleaned


def _extract_safe_words_from_chunk(chunk: str) -> list[str]:
    """Split a safe non-secret chunk (e.g. 'Kubernetes/Terraform', Cyrillic, Devanagari, Thai, CJK) into lowercase words."""

    norm = unicodedata.normalize("NFKC", chunk).casefold()
    words: list[str] = []
    cur: list[str] = []

    def _flush() -> None:
        if not cur:
            return
        w = "".join(cur).strip("-_")
        cur.clear()
        if w:
            words.append(w)

    for ch in norm:
        if is_dream_word_char(ch, has_word_prefix=bool(cur)) or (ch in ("-", "_") and cur):
            cur.append(ch)
        else:
            _flush()
    _flush()
    return words


def harvest_word_cues(
    text: str,
    *,
    source_conversation_id: str,
    source_turn_index: int,
    origin: str = "confirmed",
    external_content_tainted: bool = False,
    existing_topic_tokens: Iterable[str] = (),
    owner_term_doc_freq: Optional[Mapping[str, int]] = None,
    max_cues: int = 8,
    weight: Optional[float] = None,
) -> tuple[DreamCueInput, ...]:
    """Harvest redacted, high-entropy-filtered rare single-word cues from untainted user text.

    Evaluates every whitespace chunk in its original case before splitting punctuation
    (so Base64/AWS/JWT secrets are rejected whole while ``nginx/envoy`` splits cleanly),
    filters out common everyday words, and ranks surviving words by rarity across the
    owner's topics (``owner_term_doc_freq`` ascending, then length descending, then
    lexicographical order). Returns fewer than ``max_cues`` when fewer rare words exist,
    and returns ``()`` whenever ``external_content_tainted`` is True or source attribution
    is missing.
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
    existing = {
        unicodedata.normalize("NFKC", str(tok or "")).strip().casefold()
        for tok in existing_topic_tokens
        if str(tok or "").strip()
    }
    doc_freq = owner_term_doc_freq or {}

    # Compute secret-context words from the ORIGINAL text (carrying across line breaks when a line
    # ends with a secret label/colon/'is') before stripping labels on the whole text.
    raw_text = str(text or "")
    secret_alnum_words: set[str] = set()
    carry_secret = False
    for line in raw_text.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        line_parts = _SENTENCE_SPLIT_RE.split(stripped_line)
        for p_idx, part in enumerate(line_parts):
            if not part.strip():
                continue
            part_has_secret = (p_idx == 0 and carry_secret) or bool(_SECRET_CONTEXT_RE.search(part))
            if part_has_secret:
                for raw_tok in part.split():
                    for w in _extract_safe_words_from_chunk(raw_tok.strip(_OUTER_PUNCT)):
                        if any(c.isalpha() for c in w) and any(c.isdigit() for c in w):
                            secret_alnum_words.add(w)
        carry_secret = bool(_SECRET_CONTEXT_RE.search(stripped_line) and _LINE_ENDS_WITH_SECRET_LEAD_RE.search(stripped_line))

    # Run redaction and secret-label/phrase stripping on the WHOLE text so multi-line 'label:\nvalue' pairs match!
    sanitized_whole = sanitize_text_for_cues(raw_text)
    candidates: set[str] = set()
    for raw_chunk in sanitized_whole.split():
        chunk = raw_chunk.strip(_OUTER_PUNCT)
        if not chunk or _is_secret_or_random_chunk(chunk):
            continue
        for word in _extract_safe_words_from_chunk(chunk):
            if word in _COMMON_STOPWORDS:
                continue
            if word in existing:
                continue
            if word in secret_alnum_words:
                continue
            if is_high_entropy_or_secret_like(word):
                continue
            candidates.add(word)

    # Rank strictly by rarity in the owner's corpus first (0 DF = rarest), then length, then alphabetical.
    ranked = sorted(
        candidates,
        key=lambda w: (int(doc_freq.get(w, 0)), -len(w), w),
    )[:safe_limit]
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
    "is_secret_key_name",
    "l2_normalize",
    "quantize_embedding_int8",
    "redact_dream_text",
    "sanitize_text_for_cues",
    "shannon_entropy",
]
