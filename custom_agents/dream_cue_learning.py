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
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from ua_kernel.redaction import redact_text

_SENSITIVE_CONTENT_RULES = SensitiveContentRules()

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
# Linear-time identifier and credential helper patterns (ZERO overlapping/quadratic quantifiers).
_IDENT_RUN_RE = re.compile(
    r"[A-Za-z\u00C0-\u024F\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]"
    r"[A-Za-z0-9_\u00C0-\u024F\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF-]*"
)
_USER_SLASH_PASS_RE = re.compile(
    r"(?i)(?<![/\w])(admin|root|administrator|superuser|login|user|username)"
    r"[ \t]*/[ \t]*([^\s,;)\]}\"'`]+)"
)
_LOGIN_CONTEXT_RE = re.compile(
    r"(?i)\b(?:log\s+in|(?<!/)login(?!\s*/)|sign\s*in|connect|connecting|auth|authenticate|credentials?|creds?|ssh|sudo|basic\s+auth|username/password|user/pass)\b"
)
# Single fail-safe proximity rule for admin/root slash credentials: redact when a login/auth
# word appears within 80 chars before or 48 chars after the pair, unless that login word is
# followed within 2 words by a topic noun or preceded by 'after'/'before', or 'open'/'edit'/'view'
# stands directly before the pair.
_LOGIN_PROXIMITY_WORD_RE = re.compile(
    r"(?i)\b(?:log(?:ged|ging)?[ \t]+in|(?<!/)logins?(?!\s*/)|sign(?:ed|ing)?[ \t]*in|"
    r"connect(?:ing)?|auth(?:enticat(?:e|ion))?|credentials?|creds?|ssh|sudo|"
    r"basic[ \t]+auth|username/password|user/pass)\b"
)
_LOGIN_PRECEDED_BY_TEMPORAL_RE = re.compile(r"(?i)\b(?:after|before)[ \t]+(?:the[ \t]+)?$")
_LOGIN_FOLLOWED_BY_TOPIC_NOUN_RE = re.compile(
    r"(?i)^(?![ \t]+(?:to|into|in|on|onto|at|as|with|using|via|for|of|from)\b)"
    r"(?:[ \t]+[A-Za-z0-9_-]{1,32})?[ \t]+"
    r"(?:events?|history|failures?|attempts?|pages?|forms?|flows?|bugs?|branch(?:es)?|"
    r"emails?|keys?|logs?|metrics?|alerts?|audits?|polic(?:y|ies)|settings?|config|"
    r"screens?|modals?|buttons?|banners?|errors?|ui|ux|service|module|handler|middleware|"
    r"endpoints?|routes?|tests?|issues?|tickets?|docs?)\b"
)
_UI_ACTION_BEFORE_PAIR_RE = re.compile(r"(?i)\b(?:open|edit|view)[ \t]+[`'\"]?$")
_CJK_SEP = r"(?:(?:是|为|は|です|는|은|입니다)(?:[ \t]*[:：=])?|=>|->|:=|[:=>：])"
_CJK_SECRET_LABEL_RE = re.compile(
    r"(密码|密碼|口令|密钥|パスワード|비밀번호)[ \t]*"
    + _CJK_SEP
    + r"[ \t]*(?:`[^`\n]+`|\"[^\"\n]+\"|'[^'\n]+'|[^\s,;)\]}\"'`:：=][^\s,;)\]}\"'`]*)"
)
_CJK_SECRET_EOL_RE = re.compile(
    r"(密码|密碼|口令|密钥|パスワード|비밀번호)[ \t]*"
    + _CJK_SEP
    + r"[ \t]*$"
)
_SHORT_VERSION_SEG_RE = re.compile(r"(?i)^v\d{1,3}(?:\.\d{1,3}){0,2}$")
_CODE_FILE_EXTS = frozenset(
    {
        "py",
        "js",
        "ts",
        "tsx",
        "jsx",
        "go",
        "rs",
        "rb",
        "java",
        "c",
        "h",
        "cpp",
        "hpp",
        "sh",
        "yaml",
        "yml",
        "json",
        "toml",
        "md",
        "txt",
        "html",
        "css",
        "sql",
        "xml",
        "csv",
        "ini",
        "cfg",
        "conf",
        "env",
        "log",
    }
)
_POSSESSIVE_BEFORE_CLAVE = frozenset({"mi", "mis", "tu", "tus", "su", "sus", "nuestra", "nuestro", "vuestra", "vuestro", "my", "our", "your"})
_SAFE_SLASH_RIGHT_WORDS = frozenset(
    {
        "user",
        "users",
        "member",
        "members",
        "owner",
        "owners",
        "team",
        "teams",
        "ops",
        "dev",
        "devs",
        "viewer",
        "editor",
        "guest",
        "role",
        "roles",
        "group",
        "groups",
        "agent",
        "agents",
        "org",
        "profile",
        "settings",
        "config",
        "id",
        "name",
        "email",
        "path",
        "dir",
        "var",
        "etc",
        "usr",
        "bin",
        "home",
        "app",
        "tmp",
        "opt",
        "src",
        "docs",
        "ui",
        "api",
        "console",
        "panel",
        "dashboard",
        "readonly",
        "write",
        "read",
        "staff",
        "support",
        "service",
        "bot",
        "client",
        "server",
        "data",
        "logs",
        "auth",
        "child",
        "parent",
        "manager",
        "billing",
        "page",
    }
)
_STRONG_SLASH_ACCOUNTS = frozenset({"admin", "root", "administrator", "superuser"})
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_CURL_USER_CRED_RE = re.compile(
    r"(?i)(--user|-u)[ \t]+(?:(['\"])[^'\":\n]+:[^'\"\n]+\2|[^\s:'\"]+:[^\s'\"]+)"
)
_MYSQL_PASS_FLAG_RE = re.compile(
    r"(?i)(\b(?:mysql|mariadb|mysqldump)\b[^\n]*?[ \t])-p([^\s'\"`]+)"
)
_MYSQL_LONG_PASS_RE = re.compile(
    r"(?i)(--password(?:=|[ \t]+))([^\s'\"`]+)"
)
_XML_TAG_RE = re.compile(r"<([A-Za-z][A-Za-z0-9_:-]{0,48})>([^<\n]+)</\1>")
_BEARER_VALUE_RE = re.compile(r"(?i)\bbearer[ \t]+(?!\[REDACTED\])\S+")
_AUTH_HEADER_RE = re.compile(
    r"(?i)\bauthorization[ \t]*[:=][ \t]*(?:(?:bearer|basic|token|digest|apikey)[ \t]+)?\S+"
)
_USE_AS_SECRET_RE = re.compile(
    r"(?i)\b(?:use|set|put|enter|type|try|with)[ \t]+['\"]?(\S+?)['\"]?[ \t]+as[ \t]+(?:(?:the|our|my|a|an)[ \t]+)?([A-Za-z][A-Za-z0-9_-]*(?:[ \t]+[A-Za-z][A-Za-z0-9_-]*)?)"
)
_SERVICE_LINK_PHRASE = (
    r"(?:[ \t]+(?:for|of|on|para|de[ \t]+la|de[ \t]+el|de|del|do|da|dos|das|für|fur|von|vom|pour|du|для|от)"
    r"[ \t]+(?!(?:equals|lautet|était|etait|were|was|are|war|era|ist|est|это|is|es|é)(?:[ \t:=]|$))[^\s:=>(),;]{1,48}"
    r"(?:[ \t]+(?!(?:equals|lautet|était|etait|were|was|are|war|era|ist|est|это|is|es|é|should|will|must)(?:[ \t:=]|$))[^\s:=>(),;]{1,48}){0,2}"
    r"|[ \t]*\([^()\n]{1,32}\))"
)
_COPULA_RE = re.compile(
    r"(?i)^"
    + _SERVICE_LINK_PHRASE
    + r"?"
    + r"[ \t]+(?:(?:is|was|are|were)[ \t]+now|(?:(?:is|was|are|were)[ \t]+)?changed[ \t]+to|"
    + r"(?:(?:is|was|are|were)[ \t]+)?set[ \t]+to|(?:(?:is|was|are|were)[ \t]+)?updated[ \t]+to|"
    + r"should[ \t]+be|will[ \t]+be|must[ \t]+be|equals|lautet|était|etait|were|was|are|war|era|ist|est|это|is|es|é)"
    + r"(?:[ \t]*[:=][ \t]*|[ \t]+|$)"
)
_SEP_AFTER_LABEL_RE = re.compile(
    r"(?i)^['\"`*]{0,2}"
    + _SERVICE_LINK_PHRASE
    + r"?"
    + r"[ \t]*(?:=>|->|:=|[:=>：])[ \t]*"
)
_SECRET_PART_ENDINGS = (
    "password",
    "passwd",
    "passphrase",
    "passcode",
    "secret",
    "apikey",
    "passwort",
    "kennwort",
    "contraseña",
    "contrasena",
    "пароль",
    "密码",
    "密碼",
    "口令",
    "パスワード",
    "비밀번호",
)
# With no separator (':' / '=' / 'is'), bare 'secret', 'pass', 'pin', and 'token' require a digit,
# symbol, or high-entropy chunk so ordinary prose ('Secret Santa', 'Tests pass locally',
# 'token refresh', 'pin postgres') stays intact. Trade-off: separator-less 'token <plainword>'
# is intentionally left unredacted while 'token: <val>', 'token=<val>', 'token <with_digit>',
# and 'pw <word>' are redacted.
_STRICT_BARE_SECRET_LABELS = frozenset({"secret", "pass", "pin", "token"})
_TWO_WORD_SECRET_PAIRS = frozenset(
    {
        ("api", "key"),
        ("access", "key"),
        ("private", "key"),
        ("signing", "key"),
        ("encryption", "key"),
        ("master", "key"),
        ("secret", "key"),
        ("client", "secret"),
        ("pass", "phrase"),
        ("pass", "code"),
        ("pass", "word"),
        ("auth", "token"),
        ("auth", "key"),
        ("auth", "header"),
        ("bearer", "token"),
        ("session", "id"),
        ("session", "token"),
        ("session", "key"),
        ("session", "secret"),
        ("de", "passe"),
    }
)
_SINGLE_PART_SECRET_WORDS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "pass",
        "pw",
        "passphrase",
        "passcode",
        "pin",
        "secret",
        "apikey",
        "credential",
        "credentials",
        "bearer",
        "contraseña",
        "contrasena",
        "clave",
        "passwort",
        "kennwort",
        "geheimnis",
        "senha",
        "пароль",
        "секрет",
        "токен",
        "密码",
        "密碼",
        "口令",
        "密钥",
        "パスワード",
        "비밀번호",
    }
)
_NON_SECRET_SUFFIX_WORDS = frozenset(
    {
        "length",
        "len",
        "min",
        "max",
        "count",
        "limit",
        "budget",
        "bucket",
        "rate",
        "ttl",
        "timeout",
        "expiry",
        "expiration",
        "policy",
        "rule",
        "rules",
        "rotation",
        "days",
        "hours",
        "seconds",
        "age",
        "size",
        "width",
        "usage",
        "used",
        "cost",
        "price",
        "scanning",
        "scanner",
        "scan",
        "manager",
        "vault",
        "store",
        "path",
        "file",
        "dir",
        "url",
        "host",
        "port",
        "name",
        "type",
        "kind",
        "mode",
        "format",
        "header",
        "field",
        "column",
        "label",
        "prefix",
        "enabled",
        "disabled",
        "required",
        "optional",
        "check",
        "checks",
        "reset",
        "hash",
        "algo",
        "algorithm",
        "santa",
    }
)
_NON_SECRET_TOKEN_PREFIXES = frozenset(
    {"max", "min", "total", "avg", "num", "prompt", "input", "output", "completion", "context", "cached"}
)
_DIRECT_ADJ_IGNORE_WORDS = frozenset(
    {
        "for",
        "of",
        "on",
        "in",
        "is",
        "was",
        "are",
        "should",
        "will",
        "must",
        "to",
        "with",
        "from",
        "and",
        "ist",
        "war",
        "es",
        "era",
        "é",
        "est",
        "était",
        "etait",
        "это",
        "para",
        "or",
        "not",
        "the",
        "a",
        "an",
        "that",
        "this",
        "at",
        "by",
        "as",
        "be",
        "has",
        "have",
        "had",
        "can",
        "may",
        "might",
        "would",
        "could",
    }
) | _NON_SECRET_SUFFIX_WORDS

_SENTENCE_SPLIT_RE = re.compile(r"(?:[.!?]+(?:\s+|$)|\n+)")
_HEX_HASH_RE = re.compile(r"\b(?:0x)?[0-9a-f]{12,}\b", re.IGNORECASE)
_TRAILING_VERSION_RE = re.compile(r"^[a-z]+(?:[-_]?[0-9]{1,3})$")
_SECRET_PREFIXES = ("sk-", "sk_", "ghp_", "gho_", "glpat-", "xox", "aiza", "akia", "eyj")
_BASE64_TOKEN_RE = re.compile(r"^[A-Za-z0-9+/=_-]+$")
_DOTTED_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2,}$")
_PLAIN_ASCII_WORD_RE = re.compile(r"^(?:[a-z]+|[A-Z]+|[A-Z][a-z]+(?:[A-Z][a-z]+|[A-Z]{2,5})?)$")
_OUTER_PUNCT = "\"'`()[]{}<>.,;:!?"
MAX_DREAM_REDACTION_CHARS = 32_768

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

    sample = chunk[:256]
    has_upper = any(c.isupper() for c in sample)
    has_lower = any(c.islower() for c in sample)
    has_digit = any(c.isdigit() for c in sample)
    case_swaps = _case_transitions(sample)
    da_swaps = _digit_alpha_transitions(sample)
    ent = shannon_entropy(sample)

    # Random mixed-case chunks (e.g. AWS keys, Base64 fragments, random tokens) have >= 4 case transitions.
    if case_swaps >= 4:
        return True
    # Base64 / AWS secret key shape with '/' or '+' or trailing '=' padding: drop whole chunk before splitting!
    has_b64_symbol = ("/" in sample) or ("+" in sample) or chunk.endswith("=")
    if has_b64_symbol and _BASE64_TOKEN_RE.match(sample):
        if len(chunk) >= 16 and (
            (has_upper and has_lower)
            or (has_digit and (has_upper or has_lower))
            or ent >= 3.8
        ):
            return True
    # Dotted JWT / signed token shape (header.payload.signature): drop whole chunk before splitting!
    if _DOTTED_TOKEN_RE.match(sample) and len(chunk) >= 18:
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


def _split_label_parts(label: str) -> list[str]:
    """Split an identifier into lowercase whole parts on '_', '-', '.', whitespace, and CamelCase."""

    raw = str(label or "").strip().strip("'\"`")
    if not raw or len(raw) > 128:
        return []
    parts: list[str] = []
    for seg in re.split(r"[\s_./:-]+", raw):
        if not seg:
            continue
        for piece in _CAMEL_BOUNDARY_RE.split(seg):
            clean = piece.casefold()
            if clean:
                parts.append(clean)
    return parts


def _normalize_label_part(part: str) -> str:
    """Strip trailing digits and plural 's' (preserving 'pass' and short words)."""

    trimmed = part.rstrip("0123456789")
    if len(trimmed) >= 4 and trimmed.endswith("s") and not trimmed.endswith("ss"):
        return trimmed[:-1]
    return trimmed


def is_secret_key_name(key: str) -> bool:
    """Return True if a key/identifier names a credential via whole-part and suffix matching (O(len(key))).

    Matches prefixed/suffixed/joined/plural/numbered credential keys (``PGPASSWORD``, ``dbpassword``,
    ``DB_PASS``, ``DB_PASS_PROD``, ``MYSQL_PASS_STAGING``, ``PASS_DB``, ``DB_PASSWORD``,
    ``MYSQL_ROOT_PASSWORD``, ``OPENAI_API_KEY``, ``client_secret``, ``passwords``, ``secrets``,
    ``api_keys``, ``password1``, ``pass``, ``pw``, ``pin``, ``passcode``, ``passphrase``)
    while refusing ordinary words, bare plural ``tokens``, or metadata settings (``secretary``,
    ``passwordless``, ``password_min_length``, ``max_token``, ``token_usage``, ``pin_memory``,
    ``secret_santa``, ``secret_scanning``).
    """

    raw_parts = _split_label_parts(key)
    if not raw_parts:
        return False
    # Never treat bare plural 'tokens' (e.g. 'Total tokens: 5000', 'output tokens: 500') as a secret key;
    # compound forms like 'access_tokens' / 'auth_tokens' are still matched below.
    if raw_parts == ["tokens"]:
        return False
    if raw_parts[-1] in _NON_SECRET_SUFFIX_WORDS:
        return False
    if len(raw_parts) >= 2 and raw_parts[-2] in {"min", "max"} and raw_parts[-1] in {"length", "len", "size", "age", "days"}:
        return False
    parts = [_normalize_label_part(p) for p in raw_parts]
    if not any(parts):
        return False
    # Adjacent two-part credential names (e.g. api_key, api_keys, client_secret, access_key, auth_token, session_id).
    for a, b in zip(parts, parts[1:]):
        if (a, b) in _TWO_WORD_SECRET_PAIRS:
            return True
    for idx, part in enumerate(parts):
        if part == "pin":
            # Keep last-part-only rule for 'pin' so 'pin_memory' / 'pin-postgres' stay unredacted while
            # 'pin' and 'user_pin' are treated as secret labels.
            if idx == len(parts) - 1:
                return True
            continue
        if part == "pass":
            # Treat 'pass' as secret in any position in multi-part names (DB_PASS_PROD, PASS_DB,
            # MYSQL_PASS_STAGING) as well as bare 'pass' (separator-less prose guarded separately).
            return True
        if part in _SINGLE_PART_SECRET_WORDS:
            return True
        if any(part.endswith(ending) for ending in _SECRET_PART_ENDINGS):
            return True
        if part == "token":
            prev_part = parts[idx - 1] if idx > 0 else ""
            if prev_part in _NON_SECRET_TOKEN_PREFIXES:
                continue
            return True
    return False


def _strip_pem_private_key_blocks(text: str) -> str:
    """Linear-time PEM private key block redactor (zero regex backtracking)."""

    if "PRIVATE KEY-----" not in text:
        return text
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find("-----BEGIN ", pos)
        if start == -1:
            out.append(text[pos:])
            break
        line_end = text.find("\n", start)
        header_end = line_end if line_end != -1 else n
        header = text[start:header_end]
        if "PRIVATE KEY-----" not in header:
            out.append(text[pos : start + 11])
            pos = start + 11
            continue
        out.append(text[pos:start])
        out.append("[REDACTED]")
        end_marker = text.find("-----END ", header_end)
        if end_marker != -1:
            end_line = text.find("\n", end_marker)
            pos = end_line if end_line != -1 else n
        else:
            blank = text.find("\n\n", header_end)
            pos = blank if blank != -1 else n
    return "".join(out)


def _redact_uri_token(raw_tok: str) -> str:
    """Redact userinfo password in URIs including empty usernames and passwords containing '/'."""

    scheme_idx = raw_tok.find("://")
    if scheme_idx <= 0 or "@" not in raw_tok[scheme_idx + 3 :]:
        return raw_tok
    after_scheme = raw_tok[scheme_idx + 3 :]
    at_idx = after_scheme.rfind("@")
    if at_idx <= 0:
        return raw_tok
    userinfo = after_scheme[:at_idx]
    if ":" not in userinfo:
        return raw_tok
    user, _pw = userinfo.split(":", 1)
    return f"{raw_tok[: scheme_idx + 3]}{user}:[REDACTED]@{after_scheme[at_idx + 1 :]}"


def _looks_like_bare_secret_value(word: str, *, strict_symbol_or_digit: bool) -> bool:
    core = word.strip(_OUTER_PUNCT)
    if not core or core == "[REDACTED]":
        return False
    lower = core.casefold()
    if lower in _DIRECT_ADJ_IGNORE_WORDS or lower in _COMMON_STOPWORDS:
        return False
    if _is_secret_or_random_chunk(core):
        return True
    has_digit = any(c.isdigit() for c in core)
    has_sym = any(c in "!@#$%^&*+=~`|\\/:;?" for c in core)
    if has_digit or has_sym:
        return True
    if strict_symbol_or_digit:
        return False
    # For bare 'token <val>' / 'password <val>': require lowercase non-stopword (skip Title Case names like 'Santa').
    return core.islower() and len(core) >= 4


def _redact_secret_labels_on_line(line: str) -> tuple[str, bool]:
    """Single linear pass over one line redacting secret assignments, JSON keys, phrases, and bare secret values.

    Returns ``(redacted_line, line_ends_with_secret_lead)``.
    """

    if not line.strip():
        return line, False

    # Pre-collect identifier runs once in O(len(line))!
    matches = list(_IDENT_RUN_RE.finditer(line))
    if not matches:
        return line, False

    out: list[str] = []
    cursor = 0
    n = len(line)
    ends_with_secret_lead = False
    i = 0
    while i < len(matches):
        m = matches[i]
        if m.start() < cursor:
            i += 1
            continue
        label_start = m.start()
        label_end = m.end()
        label_text = m.group(0)
        consumed_next = False

        # Check two-word secret labels (e.g. 'api key', 'client secret', 'pass phrase').
        if i + 1 < len(matches):
            nxt = matches[i + 1]
            between = line[label_end : nxt.start()]
            if between and between.isspace():
                pair = (label_text.casefold(), nxt.group(0).casefold())
                if pair in _TWO_WORD_SECRET_PAIRS:
                    label_end = nxt.end()
                    label_text = f"{label_text} {nxt.group(0)}"
                    consumed_next = True

        # Skip Spanish 'palabra clave' / 'palabras clave' ('keyword', not a credential).
        if label_text.casefold() == "clave" and i > 0:
            prev_m = matches[i - 1]
            prev_between = line[prev_m.end() : label_start]
            if prev_between and prev_between.isspace() and prev_m.group(0).casefold() in {"palabra", "palabras"}:
                i += 1
                continue

        # Skip long unbroken runs (> 128 chars) as labels; standalone chunk check handles them in O(1).
        if len(label_text) > 128 or not is_secret_key_name(label_text):
            i += 1
            continue

        rest = line[label_end:]

        # Case 1: Separator after label (':' / '=' / '=>' / '>', optional quotes or 'for <env>'/'(<env>)').
        sep_m = _SEP_AFTER_LABEL_RE.match(rest)
        if sep_m:
            val_start = label_end + sep_m.end()
            # Preserve prefix up to label (or keep JSON/XML key structure cleanly).
            out.append(line[cursor:label_start])
            if val_start >= n:
                # Line ends right after 'password:' / 'api_key:' -> redact next line!
                out.append(line[label_start:val_start])
                cursor = n
                ends_with_secret_lead = True
                break
            sep_str = sep_m.group(0)
            after_val = line[val_start:]
            if after_val.startswith("[REDACTED]"):
                out.append(line[label_start : val_start + len("[REDACTED]")])
                cursor = val_start + len("[REDACTED]")
                i += 2 if consumed_next else 1
                continue
            # JSON / quoted / markdown-backtick value: redact up to matching closing quote/backtick.
            if after_val[0] in ("'", '"', "`"):
                q = after_val[0]
                end_q = val_start + 1
                while end_q < n:
                    if line[end_q] == "\\" and end_q + 1 < n:
                        end_q += 2
                        continue
                    if line[end_q] == q:
                        end_q += 1
                        break
                    end_q += 1
                if q == "`":
                    out.append("[REDACTED]")
                else:
                    # Keep JSON key quote formatting clean: "password": "[REDACTED]"
                    out.append(f"{line[label_start:val_start]}{q}[REDACTED]{q}")
                cursor = end_q
                i += 2 if consumed_next else 1
                continue
            # Env/inline '=' assignment: redact the single value token (so multi-var lines keep later keys).
            if "=" in sep_str and "=>" not in sep_str and "->" not in sep_str:
                val_end = val_start
                while val_end < n and not line[val_end].isspace() and line[val_end] not in (",", ";", "}", "]", ")"):
                    val_end += 1
                out.append("[REDACTED]")
                cursor = val_end
                i += 2 if consumed_next else 1
                continue
            # Colon / '=>' label (e.g. 'password: sword fish', 'passphrase: correct horse battery staple',
            # 'password for prod: secret123', 'client_secret: plainsecret'): redact to delimiter or end of line.
            val_end = val_start
            while val_end < n and line[val_end] not in (",", ";", "}", "]"):
                val_end += 1
            out.append("[REDACTED]")
            cursor = val_end
            i += 2 if consumed_next else 1
            continue

        # Case 2: Copula phrase ('my password is swordfish', "my password is 'two words'", 'DB_PASSWORD was set to xyz').
        # For plural labels ('passwords', 'secrets', 'credentials') followed by 'are'/'were', redact ONLY when
        # the following value is quoted or contains a digit/symbol ('Our passwords are zzsecret9') so ordinary
        # prose ('The passwords are hashed with argon2.', 'Our secrets are stored in Vault.') stays intact.
        is_plural_label = (
            len(label_text.rstrip("0123456789")) >= 4
            and label_text.rstrip("0123456789").casefold().endswith("s")
            and not label_text.rstrip("0123456789").casefold().endswith("ss")
        )
        cop_m = _COPULA_RE.match(rest)
        if cop_m:
            val_start = label_end + cop_m.end()
            # For Spanish 'clave' without a possessive ('La clave es usar Postgres'), require
            # a quoted or credential-shaped value (digit/symbol/high-entropy); 'Mi clave es ...' always redacts.
            require_cred_shape_for_copula = is_plural_label
            if label_text.casefold() == "clave":
                has_possessive = False
                if i > 0:
                    prev_m = matches[i - 1]
                    prev_between = line[prev_m.end() : label_start]
                    if (
                        prev_between
                        and prev_between.isspace()
                        and prev_m.group(0).casefold() in _POSSESSIVE_BEFORE_CLAVE
                    ):
                        has_possessive = True
                if not has_possessive:
                    require_cred_shape_for_copula = True
            if require_cred_shape_for_copula:
                if val_start >= n:
                    cop_m = None
                elif line[val_start] not in ("'", '"', "`"):
                    peek_end = val_start
                    while (
                        peek_end < n
                        and not line[peek_end].isspace()
                        and line[peek_end] not in (",", ";", "}", "]")
                    ):
                        peek_end += 1
                    peek_tok = line[val_start:peek_end]
                    if not _looks_like_bare_secret_value(peek_tok, strict_symbol_or_digit=True):
                        cop_m = None
        if cop_m:
            val_start = label_end + cop_m.end()
            out.append(line[cursor:label_start])
            if val_start >= n:
                out.append("[REDACTED]")
                cursor = n
                ends_with_secret_lead = True
                break
            if "phrase" in label_text.casefold():
                out.append("[REDACTED]")
                cursor = n
                break
            if line[val_start] in ("'", '"', "`"):
                q = line[val_start]
                end_q = val_start + 1
                while end_q < n:
                    if line[end_q] == "\\" and end_q + 1 < n:
                        end_q += 2
                        continue
                    if line[end_q] == q:
                        end_q += 1
                        break
                    end_q += 1
                out.append("[REDACTED]")
                cursor = end_q
                i += 2 if consumed_next else 1
                continue
            val_end = val_start
            while val_end < n and not line[val_end].isspace() and line[val_end] not in (",", ";", "}", "]"):
                val_end += 1
            out.append("[REDACTED]")
            cursor = val_end
            i += 2 if consumed_next else 1
            continue

        # Case 3: Bare adjacent '<secret_label> <val>' with no separator.
        if i + (2 if consumed_next else 1) < len(matches) or rest.lstrip():
            ws_len = len(rest) - len(rest.lstrip(" \t"))
            if ws_len > 0:
                val_start = label_end + ws_len
                val_end = val_start
                while val_end < n and not line[val_end].isspace():
                    val_end += 1
                val_tok = line[val_start:val_end]
                l_low = label_text.casefold()
                # For bare 'secret', 'pass', 'pin', 'token', 'pw' with no separator, require a digit,
                # symbol, or random/high-entropy chunk so ordinary prose ('Tests pass locally',
                # 'Please pass data', 'token refresh', 'pin postgres', 'pin numpy to 1.26') stays intact.
                strict_sym = l_low in _STRICT_BARE_SECRET_LABELS
                if _looks_like_bare_secret_value(val_tok, strict_symbol_or_digit=strict_sym):
                    out.append(line[cursor:label_start])
                    out.append("[REDACTED]")
                    cursor = val_end
                    i += 2 if consumed_next else 1
                    continue

        # Check if the line ends right on this bare secret label (multi-line carry).
        if not rest.strip():
            ends_with_secret_lead = True

        i += 2 if consumed_next else 1

    out.append(line[cursor:])
    return "".join(out), ends_with_secret_lead


def _line_has_secret_label(line: str) -> bool:
    """Return True if a sentence/line contains a credential label, credential URI, or CLI secret flag."""

    if "://" in line and "@" in line:
        for tok in line.split():
            s_idx = tok.find("://")
            if s_idx > 0 and ":" in tok[s_idx + 3 : tok.rfind("@")]:
                return True
    if _MYSQL_PASS_FLAG_RE.search(line) or _MYSQL_LONG_PASS_RE.search(line) or _CURL_USER_CRED_RE.search(line):
        return True
    if "PRIVATE KEY-----" in line or _AUTH_HEADER_RE.search(line) or _BEARER_VALUE_RE.search(line):
        return True
    if _CJK_SECRET_LABEL_RE.search(line) or _CJK_SECRET_EOL_RE.search(line):
        return True
    if _redact_user_slash_pass_on_line(line) != line:
        return True
    matches = list(_IDENT_RUN_RE.finditer(line))
    for i, m in enumerate(matches):
        w = m.group(0)
        if w.casefold() == "clave" and i > 0:
            prev_m = matches[i - 1]
            prev_between = line[prev_m.end() : m.start()]
            if prev_between and prev_between.isspace() and prev_m.group(0).casefold() in {"palabra", "palabras"}:
                continue
        if len(w) <= 128 and is_secret_key_name(w):
            # Only treat as secret context when accompanied by a separator, copula (singular), quote, tag, or value.
            rest = line[m.end() :]
            w_trim = w.rstrip("0123456789").casefold()
            is_plural_w = len(w_trim) >= 4 and w_trim.endswith("s") and not w_trim.endswith("ss")
            if _SEP_AFTER_LABEL_RE.match(rest) or rest.startswith("</"):
                return True
            cop_m = _COPULA_RE.match(rest)
            if cop_m:
                strict_copula = is_plural_w
                if w.casefold() == "clave":
                    has_poss = False
                    if i > 0:
                        prev_m = matches[i - 1]
                        prev_between = line[prev_m.end() : m.start()]
                        if (
                            prev_between
                            and prev_between.isspace()
                            and prev_m.group(0).casefold() in _POSSESSIVE_BEFORE_CLAVE
                        ):
                            has_poss = True
                    if not has_poss:
                        strict_copula = True
                if not strict_copula:
                    return True
                after_cop = rest[cop_m.end() :].lstrip(" \t")
                if after_cop:
                    if after_cop[0] in ("'", '"', "`"):
                        return True
                    first_tok = after_cop.split(None, 1)[0].rstrip(",;}]")
                    if _looks_like_bare_secret_value(first_tok, strict_symbol_or_digit=True):
                        return True
            ws_len = len(rest) - len(rest.lstrip(" \t"))
            if ws_len > 0:
                val_tok = rest[ws_len:].split(None, 1)[0]
                if _looks_like_bare_secret_value(
                    val_tok, strict_symbol_or_digit=(w.casefold() in _STRICT_BARE_SECRET_LABELS)
                ):
                    return True
            if not rest.strip():
                return True
        if i + 1 < len(matches):
            nxt = matches[i + 1]
            between = line[m.end() : nxt.start()]
            if between and between.isspace() and (w.casefold(), nxt.group(0).casefold()) in _TWO_WORD_SECRET_PAIRS:
                return True
    return False


def _is_plain_slash_path_or_slug(rhs_clean: str) -> bool:
    """Return True for ordinary filenames, slugs, paths, and short versions like 'billing-page', 'users.py', 'api/v1', 'v2'."""

    if not rhs_clean:
        return False
    # Only allow letters, digits, and path/slug separators ('-', '_', '.', '/').
    if any(not (ch.isalnum() or ch in "-_./") for ch in rhs_clean):
        return False
    segs = [s for s in re.split(r"[-_./]+", rhs_clean) if s]
    if not segs:
        return False
    for seg in segs:
        if is_secret_key_name(seg):
            return False
        if seg.isalpha() or _SHORT_VERSION_SEG_RE.match(seg):
            continue
        return False
    return True


def _is_filename_with_known_ext(rhs_clean: str) -> bool:
    if "." not in rhs_clean:
        return False
    ext = rhs_clean.rsplit(".", 1)[-1].casefold()
    return ext in _CODE_FILE_EXTS


def _has_proximity_login_context(line: str, start: int, end: int) -> bool:
    """Return True when a qualifying login/auth word appears near ``line[start:end]``."""

    before = line[max(0, start - 80) : start]
    if _UI_ACTION_BEFORE_PAIR_RE.search(before):
        return False
    after = line[end : min(len(line), end + 48)]
    for win in (before, after):
        for lm in _LOGIN_PROXIMITY_WORD_RE.finditer(win):
            if _LOGIN_PRECEDED_BY_TEMPORAL_RE.search(win[: lm.start()]):
                continue
            if _LOGIN_FOLLOWED_BY_TOPIC_NOUN_RE.match(win[lm.end() :]):
                continue
            return True
    return False


def _redact_user_slash_pass_on_line(line: str) -> str:
    has_login_ctx = bool(_LOGIN_CONTEXT_RE.search(line))

    def _sub(match: re.Match[str]) -> str:
        acct = match.group(1).casefold()
        rhs = match.group(2)
        rhs_clean = rhs.strip(".,;:!?*`")
        rhs_low = rhs_clean.casefold()
        if not rhs_clean or rhs_clean == "[REDACTED]" or rhs_low in _SAFE_SLASH_RIGHT_WORDS:
            return match.group(0)
        if _is_plain_slash_path_or_slug(rhs_clean):
            if (
                acct in _STRONG_SLASH_ACCOUNTS
                and "/" not in rhs_clean
                and not _SHORT_VERSION_SEG_RE.match(rhs_clean)
                and not _is_filename_with_known_ext(rhs_clean)
                and _has_proximity_login_context(line, match.start(), match.end())
            ):
                return f"{match.group(1)}/[REDACTED]"
            return match.group(0)
        looks_like_cred = (
            any(ch.isdigit() for ch in rhs_clean)
            or any(not (ch.isalnum() or ch in "-_./") for ch in rhs_clean)
            or is_secret_key_name(rhs_clean)
            or _is_secret_or_random_chunk(rhs_clean)
        )
        if looks_like_cred:
            return f"{match.group(1)}/[REDACTED]"
        if acct in _STRONG_SLASH_ACCOUNTS and has_login_ctx:
            return f"{match.group(1)}/[REDACTED]"
        return match.group(0)

    return _USER_SLASH_PASS_RE.sub(_sub, line)


def _apply_bounded_shared_redaction(line: str) -> str:
    """Run ``redact_text`` and ``SensitiveContentRules`` in linear time even on 32KB hyphenated tokens."""

    # Fast path: ordinary lines have no unbroken non-whitespace run over 512 chars.
    if len(line) <= 512 or not any(len(tok) > 512 for tok in line.split()):
        line = redact_text(line)
        line, _sensitive_findings = _SENSITIVE_CONTENT_RULES.redact(line, replacement="[REDACTED]")
        return line

    # Split ONLY oversized unbroken tokens (>512 chars) into <=256-char chunks while keeping
    # every stretch of ordinary words and spaces intact so multi-word card/IBAN/SSN patterns match.
    out_parts: list[str] = []
    ordinary_buf: list[str] = []

    def _flush_ordinary() -> None:
        if not ordinary_buf:
            return
        stretch = "".join(ordinary_buf)
        ordinary_buf.clear()
        s_red = redact_text(stretch)
        s_red, _ = _SENSITIVE_CONTENT_RULES.redact(s_red, replacement="[REDACTED]")
        out_parts.append(s_red)

    for part in re.split(r"(\s+)", line):
        if not part:
            continue
        if part.isspace() or len(part) <= 512:
            ordinary_buf.append(part)
            continue
        _flush_ordinary()
        if _is_secret_or_random_chunk(part.strip(_OUTER_PUNCT)):
            out_parts.append("[REDACTED]")
            continue
        pieces: list[str] = []
        for pos in range(0, len(part), 256):
            chunk = part[pos : pos + 256]
            c_red = redact_text(chunk)
            c_red, _ = _SENSITIVE_CONTENT_RULES.redact(c_red, replacement="[REDACTED]")
            pieces.append(c_red)
        out_parts.append("".join(pieces))
    _flush_ordinary()
    return "".join(out_parts)


def redact_dream_text(text: str) -> str:
    """Linear-time O(N) redactor for credentials across env vars, JSON, XML, URIs, CLI flags, PEM blocks, and prose.

    Preserves readable structure, line breaks, and non-secret prose (including 'secretary',
    'Secret Santa', 'Secret Scanning', 'token usage', 'max_token=4096', 'password_min_length=12')
    while replacing secret values with ``[REDACTED]``.
    """

    raw = str(text or "")
    if not raw:
        return ""
    cleaned = _strip_pem_private_key_blocks(raw)
    cleaned = _CURL_USER_CRED_RE.sub(r"\1 [REDACTED]", cleaned)
    cleaned = _MYSQL_PASS_FLAG_RE.sub(r"\1-p[REDACTED]", cleaned)
    cleaned = _MYSQL_LONG_PASS_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _AUTH_HEADER_RE.sub(" [REDACTED] ", cleaned)
    cleaned = _BEARER_VALUE_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _XML_TAG_RE.sub(
        lambda m: f"<{m.group(1)}>[REDACTED]</{m.group(1)}>" if is_secret_key_name(m.group(1)) else m.group(0),
        cleaned,
    )
    cleaned = _USE_AS_SECRET_RE.sub(
        lambda m: "[REDACTED]" if is_secret_key_name(m.group(2)) else m.group(0),
        cleaned,
    )

    # Run line-level URI + secret-label redaction BEFORE generic single-token redact_text
    # so multi-word passphrases and 'password: sword fish' lose all words instead of only word 1.
    redacted_lines: list[str] = []
    carry_secret_next_line = False
    for line in cleaned.splitlines():
        if not line.strip():
            redacted_lines.append("")
            continue
        if carry_secret_next_line:
            redacted_lines.append("[REDACTED]")
            carry_secret_next_line = False
            continue
        # Step A: URI userinfo passwords (handles empty user and '/' inside passwords).
        if "://" in line and "@" in line:
            line = " ".join(_redact_uri_token(tok) for tok in line.split())
        # Step B: Inline CJK/Japanese/Korean secret labels (plus EOL next-line carry), slash credentials, and linear label pass.
        cjk_eol_carry = False
        cjk_replaced = _CJK_SECRET_LABEL_RE.sub("[REDACTED]", line)
        if cjk_replaced != line:
            line = cjk_replaced
        elif _CJK_SECRET_EOL_RE.search(line):
            line = _CJK_SECRET_EOL_RE.sub("[REDACTED]", line)
            cjk_eol_carry = True
        line = _redact_user_slash_pass_on_line(line)
        line, next_carry = _redact_secret_labels_on_line(line)
        carry_secret_next_line = next_carry or cjk_eol_carry
        # Step C: Apply system redact_text and knowledge SensitiveContentRules in linear time.
        line = _apply_bounded_shared_redaction(line)
        # Step D: Standalone high-entropy / AWS / Base64 / JWT token check (O(len(line))).
        out_tokens: list[str] = []
        for raw_tok in line.split():
            core = raw_tok.strip(_OUTER_PUNCT)
            if (
                core
                and "[REDACTED]" not in core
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

    # Drop any sentence/line containing a credential label or carry-over secret line BEFORE
    # harvesting learned cues so no credential word can ever enter dream_topic_cues.
    raw_text = str(text or "")[:MAX_DREAM_REDACTION_CHARS]
    safe_segments: list[str] = []
    carry_secret = False
    for line in raw_text.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        if carry_secret:
            carry_secret = False
            continue
        line_parts = _SENTENCE_SPLIT_RE.split(stripped_line)
        for part in line_parts:
            clean_part = part.strip()
            if not clean_part:
                continue
            if _line_has_secret_label(clean_part):
                continue
            safe_segments.append(clean_part)
        # Carry secret skip to next line if this line ends with a secret label header.
        _red_line, label_carry = _redact_secret_labels_on_line(stripped_line)
        carry_secret = label_carry or bool(_CJK_SECRET_EOL_RE.search(stripped_line))

    sanitized_whole = sanitize_text_for_cues("\n".join(safe_segments))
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
    "MAX_DREAM_REDACTION_CHARS",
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
