"""Reusable wildcard NATS wire-tap observer for PII and secret leak detection in live tests.

Subscribes to ``>`` (every NATS subject including ``ua.v1.>``, ``$O.`` blob chunks,
``$KV.`` state buckets, and ``_INBOX.`` replies) and scans raw bytes, URL-encoded,
standard base64, URL-safe base64, and JSON-decoded strings for any planted secret or
gateway-only identifier.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import re
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import quote as url_quote

_B64_TOKEN_RE = re.compile(r"[A-Za-z0-9+/_-]{12,}={0,2}")


def _iter_json_strings(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            found.append(str(k))
            found.extend(_iter_json_strings(v))
    elif isinstance(value, list):
        for item in value:
            found.extend(_iter_json_strings(item))
    return found


def _decode_base64_candidates(text: str) -> list[bytes]:
    """Decode plausible base64/base64url tokens and dot-separated JWT/JWS segments (F5)."""
    decoded: list[bytes] = []
    seen_tokens: set[str] = set()
    for match in _B64_TOKEN_RE.finditer(text):
        token = match.group(0)
        if token in seen_tokens:
            continue
        seen_tokens.add(token)
        stripped = token.rstrip("=")
        if len(stripped) < 12 or len(stripped) % 4 == 1:
            continue
        padded = stripped + ("=" * ((4 - len(stripped) % 4) % 4))
        try:
            if "+" in padded or "/" in padded:
                decoded.append(base64.b64decode(padded, validate=True))
            else:
                decoded.append(base64.urlsafe_b64decode(padded))
        except Exception:
            continue
    return decoded


def build_scan_variants(identifiers: Sequence[str]) -> tuple[tuple[str, bytes], ...]:
    """Build raw, URL-encoded, and 3-alignment standard/urlsafe base64 byte needles (F5)."""
    seen: set[bytes] = set()
    variants: list[tuple[str, bytes]] = []
    for ident in identifiers:
        if not ident:
            continue
        raw = ident.encode("utf-8")
        candidates: list[bytes] = [
            raw,
            url_quote(ident, safe="").encode("utf-8"),
        ]
        # Include all 3 base64/base64url byte-offset alignments (0, 1, 2 mod 3) so an identifier
        # embedded at any offset inside a larger base64 payload (such as a JWT/JWS body) is caught.
        for encoder in (base64.b64encode, base64.urlsafe_b64encode):
            direct = encoder(raw).rstrip(b"=")
            candidates.append(direct)
            if len(raw) >= 6:
                for offset in (0, 1, 2):
                    shifted = encoder((b"\x00" * offset) + raw).rstrip(b"=")
                    lead_trim = 0 if offset == 0 else offset + 1
                    trail_trim = 1 if (offset + len(raw)) % 3 != 0 else 0
                    interior = shifted[lead_trim : len(shifted) - trail_trim if trail_trim else None]
                    if len(interior) >= 8:
                        candidates.append(interior)
        for cand in candidates:
            if cand and cand not in seen:
                seen.add(cand)
                variants.append((ident, cand))
    return tuple(variants)


@dataclass(frozen=True)
class CapturedWireFrame:
    subject: str
    size_bytes: int
    raw: bytes
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class SecretWireTap:
    """Wildcard ``>`` NATS wire tap checking every captured frame for planted secrets/PII."""

    planted_identifiers: tuple[str, ...]
    captured: list[CapturedWireFrame] = field(default_factory=list)
    leaks: list[tuple[str, str]] = field(default_factory=list)
    _variants: tuple[tuple[str, bytes], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._variants = build_scan_variants(self.planted_identifiers)

    def record(self, subject: str, raw: bytes, headers: Optional[Mapping[str, str]] = None) -> None:
        norm_headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self.captured.append(CapturedWireFrame(subject=subject, size_bytes=len(raw), raw=raw, headers=norm_headers))
        self._scan(subject, raw, norm_headers)

    def _scan_decoded_segments(self, subject: str, text: str) -> None:
        for decoded in _decode_base64_candidates(text):
            for ident in self.planted_identifiers:
                if not ident:
                    continue
                raw_ident = ident.encode("utf-8")
                url_ident = url_quote(ident, safe="").encode("utf-8")
                if raw_ident in decoded or url_ident in decoded:
                    self.leaks.append((subject, f"b64_decoded:{ident}"))

    def _scan(self, subject: str, raw: bytes, headers: dict[str, str]) -> None:
        blobs = [subject.encode("utf-8"), raw]
        blobs.extend(f"{k}:{v}".encode("utf-8") for k, v in headers.items())
        for ident, needle in self._variants:
            if any(needle in blob for blob in blobs):
                self.leaks.append((subject, ident))
        for val in headers.values():
            self._scan_decoded_segments(subject, val)
        if raw:
            try:
                raw_text = raw.decode("utf-8")
            except UnicodeDecodeError:
                raw_text = ""
            if raw_text:
                self._scan_decoded_segments(subject, raw_text)
        if raw and raw.lstrip().startswith((b"{", b"[")):
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception:
                return
            for text in _iter_json_strings(parsed):
                for ident in self.planted_identifiers:
                    if ident and ident in text:
                        self.leaks.append((subject, f"json:{ident}"))
                self._scan_decoded_segments(subject, text)

    def scan_text(self, label: str, text: str) -> list[tuple[str, str]]:
        """Scan prompt or rendered text for any planted secret/PII identifier."""
        hits: list[tuple[str, str]] = []
        raw = text.encode("utf-8")
        for ident, needle in self._variants:
            if needle in raw or ident in text:
                hits.append((label, ident))
        return hits

    async def attach(self, nc: Any, *, subject: str = ">") -> Any:
        """Subscribe to ``subject`` (default wildcard ``>``) on a live nats-py connection."""

        async def _on_msg(msg: Any) -> None:
            self.record(str(msg.subject), bytes(msg.data), getattr(msg, "headers", None))

        sub = await nc.subscribe(subject, cb=_on_msg)
        await nc.flush()
        return sub
