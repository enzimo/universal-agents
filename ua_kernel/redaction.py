"""Redaction helpers for broker command output."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

SECRET_KEY_MARKERS = frozenset(
    {
        "password",
        "passwords",
        "token",
        "tokens",
        "secret",
        "secrets",
        "credential",
        "credentials",
        "session",
        "sessions",
        "key",
        "keys",
        # Bitwarden CLI `bw unlock --response` returns the session under
        # `data.raw`; broker diagnostics must never render that value.
        "raw",
        "totp",
        "totps",
        "value",
    }
)
# Bitwarden vault items store private secret notes under `notes`, so vault and
# broker-diagnostic redaction hides `notes` by default. Generic `http:*` web
# APIs (such as Control Center workspaces or release notes) return ordinary
# user content under `notes`, so web API responses recurse into `notes` instead
# of hiding the whole field while still redacting nested secret keys, known
# credentials, and token-shaped values inside it.
VAULT_SECRET_KEY_MARKERS = frozenset({"notes"})
NON_SECRET_KEY_NAMES = frozenset(
    {
        # GitHub Projects v2 stores board status and custom fields here. These
        # are task metadata, not credential values.
        "fieldvaluebyname",
        "fieldvalues",
        # Diagnostic metadata records presence, source, length, or extraction
        # state only. These keys must remain visible in broker failure logs.
        "bwsessionenvpresent",
        "bwsessionfile",
        "bwsessionfilepresent",
        "clientsecretfieldchars",
        "clientsecretfieldpresent",
        "clientsecretpresent",
        "clientsecretsource",
        "credentialstatepersisted",
        "envbwclientsecretpresent",
        "envbwsessionpresent",
        "forcelogin",
        "forceloginclearedbwsessionenv",
        "masterpasswordchars",
        "masterpasswordhassurroundingwhitespace",
        "masterpasswordpresent",
        "sessionfile",
        "unlockrawexitcode",
        "unlockrawsessionextracted",
        "unlockrawstderrbytes",
        "unlockrawstdoutbytes",
    }
)
# Paging bookmarks are named "...token" but are not credentials: an API returns
# them so the caller can ask for the next page, and they are useless without the
# caller's own sign-in. Hiding them stops an agent from reading past the first
# page (gog's Gmail search returns 10 results and a nextPageToken by default).
# Matched on the key's words: Google APIs end with "page token" or "sync token"
# (nextPageToken, pageToken, startPageToken, studentsNextPageToken,
# nextSyncToken); X uses next_token, previous_token and pagination_token.
# Only their final "token" word is exempt; every other secret marker still
# applies so a name such as passwordPageToken cannot expose a credential.
PAGING_BOOKMARK_KEY_ENDINGS = (("page", "token"), ("sync", "token"))
PAGING_BOOKMARK_KEYS = frozenset(
    {("next", "token"), ("previous", "token"), ("pagination", "token")}
)
# Token shapes: GitHub, GitLab, Slack and broker tokens; JWTs; and model
# provider keys, which the broker stores since 2026-10 (secure_tool_broker.
# model_keys): OpenAI-style "sk-" keys (also sk-ant-, sk-or-, sk-proj-),
# Google "AIza" keys and xAI "xai-" keys.
#
# - GitHub: every token GitHub issues, not only personal ones. The browser
#   sign-in, which is the default here (ua_kernel.auth_methods), stores a
#   "gho_" token; apps use "ghu_", "ghs_" and "ghr_". These four are matched
#   as GitHub writes them (lower-case prefix, then at least 30 letters and
#   digits), because "GHS" and "GHO" are also ordinary abbreviations: a
#   column named ghs_classification is not a credential, and this pattern
#   also decides which knowledge pages are refused.
# - GitLab and Slack separate the prefix with "-" ("glpat-...", "xoxb-...");
#   the "_" form is kept so nothing redacted before stops being redacted.
# - JWTs: three long segments, or three segments whose first two start with
#   "eyJ" (base64 of '{"'), which also covers a header as short as
#   {"alg":"HS256"}, 20 characters.
#
# Every alternative must stay linear on hostile input. The two JWT shapes need
# a "." after a run of segment characters, so they may start only where the
# character before is not a segment character: once per run. The long-segment
# shape used to start at every word boundary, and "-" is a segment character
# but not a word character, so a long run such as "a-a-a-..." or base64url
# data was rescanned from each "-": 80,000 characters took 17 seconds, in the
# broker and in every caller that redacts text from a web page, a command or a
# chat message. Starting at the run's first character matches everything the
# word-boundary start matched, with the same or a longer first segment.
_SEGMENT = r"[A-Za-z0-9_-]"
SECRET_VALUE_RE = re.compile(
    r"(?i)\b(?:ghp|github_pat|stb|acu|aca)_[A-Za-z0-9_=-]{12,}\b|"
    r"\b(?-i:gh[ousr]_)[A-Za-z0-9]{30,}\b|"
    r"\b(?:glpat|xox[baprs])[_-][A-Za-z0-9_=-]{12,}\b|"
    rf"(?<!{_SEGMENT}){_SEGMENT}{{32,}}\.{_SEGMENT}{{16,}}\.{_SEGMENT}{{16,}}\b|"
    rf"(?<!{_SEGMENT})eyJ{_SEGMENT}{{10,}}\.eyJ{_SEGMENT}{{4,}}\.{_SEGMENT}{{16,}}\b|"
    r"\b(?:sk|xai)-[A-Za-z0-9_-]{16,}|"
    r"\bAIza[A-Za-z0-9_-]{30,}"
)
# Word boundaries inside a key name: "apiKey" (lower then upper) and "APIKey"
# (the last capital of an acronym starts the next word). Without the second
# rule "APIKey", "DBPassword" and "IDToken" were one word each, matched no
# secret marker and kept their values.
CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
KEY_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def redact_text(value: str) -> str:
    return SECRET_VALUE_RE.sub("[REDACTED]", value)


def _key_tokens(key: str) -> list[str]:
    split_camel = CAMEL_BOUNDARY_RE.sub("_", key)
    return [token.lower() for token in KEY_TOKEN_RE.findall(split_camel)]


def _is_paging_bookmark_key(key_tokens: list[str]) -> bool:
    words = tuple(key_tokens)
    return words in PAGING_BOOKMARK_KEYS or any(
        words[-len(ending):] == ending for ending in PAGING_BOOKMARK_KEY_ENDINGS
    )


def _is_secret_key(key: Any, *, redact_vault_notes: bool = True) -> bool:
    key_text = str(key)
    normalized = re.sub(r"[^A-Za-z0-9]+", "", key_text).lower()
    if normalized in NON_SECRET_KEY_NAMES:
        return False
    key_tokens = _key_tokens(key_text)
    if _is_paging_bookmark_key(key_tokens):
        # The bookmark suffix must not override a credential-marked prefix.
        key_tokens = key_tokens[:-1]
    markers = SECRET_KEY_MARKERS | VAULT_SECRET_KEY_MARKERS if redact_vault_notes else SECRET_KEY_MARKERS
    return any(token in markers for token in key_tokens)


def redact_json(value: Any, *, redact_vault_notes: bool = True) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, child in value.items():
            if _is_secret_key(key, redact_vault_notes=redact_vault_notes):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = redact_json(child, redact_vault_notes=redact_vault_notes)
        return redacted
    if isinstance(value, list):
        return [redact_json(child, redact_vault_notes=redact_vault_notes) for child in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def parse_and_redact_stdout(stdout: str) -> tuple[Any | None, str]:
    raw = stdout.strip()
    if not raw:
        return None, ""
    try:
        return redact_json(json.loads(raw)), ""
    except json.JSONDecodeError:
        return None, redact_text(stdout)
    except RecursionError:
        # Output nested deeper than the interpreter recurses (about a thousand levels) cannot
        # be walked key by key. Treat it as text, as any other output that is not usable JSON,
        # instead of failing the command with an error no caller expects.
        logger.warning(
            "Command output is nested too deeply to redact as JSON; redacting it as text. "
            "event=redaction_json_too_deep chars=%s",
            len(raw),
        )
        return None, redact_text(stdout)
