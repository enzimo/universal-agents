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
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import quote as url_quote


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


def build_scan_variants(identifiers: Sequence[str]) -> tuple[tuple[str, bytes], ...]:
    """Build raw, URL-encoded, standard-base64, and urlsafe-base64 byte needles."""
    seen: set[bytes] = set()
    variants: list[tuple[str, bytes]] = []
    for ident in identifiers:
        if not ident:
            continue
        raw = ident.encode("utf-8")
        candidates = (
            raw,
            url_quote(ident, safe="").encode("utf-8"),
            base64.b64encode(raw).rstrip(b"="),
            base64.urlsafe_b64encode(raw).rstrip(b"="),
        )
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

    def _scan(self, subject: str, raw: bytes, headers: dict[str, str]) -> None:
        blobs = [subject.encode("utf-8"), raw]
        blobs.extend(f"{k}:{v}".encode("utf-8") for k, v in headers.items())
        for ident, needle in self._variants:
            if any(needle in blob for blob in blobs):
                self.leaks.append((subject, ident))
        if raw and raw.lstrip().startswith((b"{", b"[")):
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception:
                return
            for text in _iter_json_strings(parsed):
                for ident in self.planted_identifiers:
                    if ident and ident in text:
                        self.leaks.append((subject, f"json:{ident}"))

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
