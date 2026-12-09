"""Authority-signed cross-process signal of confirmed NATS user key revocations.

``InstallationAuthority`` writes this 0600 JSON document under
``InstanceLayout.trust_nats_revocations_path`` (``trust/nats-revocations.json``) on startup
and after each confirmed ``$SYS.REQ.CLAIMS.UPDATE`` + ``ACCOUNTZ`` revocation.
``team_services.partitions.PartitionService`` verifies the document against the installation's
authority anchor keys in its ``TrustStore`` so partition handovers complete promptly on the
bundled operator-mode NATS server without any in-process test hook.

Security properties:
- Signed with the authority's Ed25519 application key over domain-separated RFC 8785 canonical
  JSON (``NATS_REVOCATIONS_SIGNAL_DOMAIN``).
- Written atomically as mode ``0600`` via ``write_private_file`` and read with
  ``read_private_file`` (rejecting symlinks, FIFOs, and group/world-readable files).
- Readers enforce monotonic ``sequence`` across reads (and reject differing payloads at the same
  sequence), so replaying an older signed file or tampering fails closed.
- Any missing, unreadable, non-0600, wrong-installation, invalid-signature, rolled-back, or
  ``supports_instant_revocation=false`` file fails closed: ``is_revoked()`` returns ``False`` so
  ``PartitionService`` falls back to waiting ``credential_lifetime_seconds + CLOCK_SKEW_SECONDS``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import rfc8785
from cryptography.exceptions import InvalidSignature

from custom_messages.wire.encoding import b64url, b64url_decode, format_timestamp
from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS
from custom_messages.wire.trust import TrustStore
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1 import nkeys
from custom_transport.protocol1.host_keys import AuthorityKeys
from custom_transport.protocol1.private_files import NotAPrivateFile, read_private_file, write_private_file
from custom_transport.protocol1.trust_state import PersistentTrustStore

NATS_REVOCATIONS_SIGNAL_VERSION = 1
NATS_REVOCATIONS_SIGNAL_DOMAIN = b"universal-agents/nats-key-revocations/v1\n"
# Retain confirmed revocations across the full 30-day host certificate lifetime plus clock skew (C18):
# PartitionService checks all unexpired host certificates (up to 30 days) for revocation, whereas
# OperatorModeRevoker prunes the NATS account JWT at the shorter user-JWT expiry (~900s).
DEFAULT_SIGNAL_RETENTION_SECONDS = 30 * 24 * 3600 + CLOCK_SKEW_SECONDS
# Freshness lifetime of each signed signal snapshot (SEC-03): matches the authority's 24h
# revocations window and is re-signed every 6h in upkeep(), failing closed if stale.
DEFAULT_SIGNAL_LIFETIME_SECONDS = 24 * 3600
SIGNAL_RESIGN_INTERVAL = timedelta(hours=6)
_EXPECTED_UNSIGNED_KEYS = frozenset({
    "version",
    "installation",
    "key_id",
    "sequence",
    "updated_at",
    "expires_at",
    "supports_instant_revocation",
    "confirmed_revocations",
})
_DEFAULT_WARNING_THROTTLE_SECONDS = 30.0
_LOGGER = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class NatsRevocationsSignalError(RuntimeError):
    """The NATS revocations signal file is unreadable, non-private, malformed, or fails signature verification."""


@dataclass(frozen=True)
class VerifiedNatsRevocationsSignal:
    """One verified authority-signed NATS revocations signal document."""

    installation: str
    key_id: str
    sequence: int
    updated_at: datetime
    expires_at: datetime
    supports_instant_revocation: bool
    confirmed_revocations: Mapping[str, int]


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _canonical_signing_bytes(unsigned: Mapping[str, Any]) -> bytes:
    return NATS_REVOCATIONS_SIGNAL_DOMAIN + rfc8785.dumps(dict(unsigned))


def _validate_confirmed_revocations(
    raw_confirmed: Mapping[str, Any],
    *,
    cutoff: Optional[int] = None,
    error_cls: type[Exception],
) -> dict[str, int]:
    validated: dict[str, int] = {}
    for key, revoke_until in raw_confirmed.items():
        if not isinstance(key, str) or not _is_strict_int(revoke_until) or revoke_until <= 0:
            raise error_cls("confirmed_revocations must map NATS public keys to positive integer unix timestamps")
        try:
            nkeys.public_key_bytes(key)
        except ValueError as exc:
            raise error_cls(f"confirmed_revocations contains invalid NATS user key: {key!r}") from exc
        if cutoff is None or revoke_until >= cutoff:
            validated[key] = int(revoke_until)
    return validated


def sign_nats_revocations_signal(
    authority: AuthorityKeys,
    *,
    sequence: int,
    supports_instant_revocation: bool,
    confirmed_revocations: Mapping[str, int],
    now: datetime,
    retention_seconds: int = DEFAULT_SIGNAL_RETENTION_SECONDS,
    lifetime_seconds: int = DEFAULT_SIGNAL_LIFETIME_SECONDS,
) -> dict[str, Any]:
    """Build and sign a NATS revocations signal document with ``authority``'s Ed25519 private key."""

    if not _is_strict_int(sequence) or sequence < 1:
        raise ValueError("sequence must be a positive integer")
    if not isinstance(supports_instant_revocation, bool):
        raise ValueError("supports_instant_revocation must be a bool")
    if not _is_strict_int(retention_seconds) or retention_seconds < CLOCK_SKEW_SECONDS:
        raise ValueError("retention_seconds must be an integer >= CLOCK_SKEW_SECONDS")
    if not _is_strict_int(lifetime_seconds) or lifetime_seconds < 1:
        raise ValueError("lifetime_seconds must be a positive integer")

    cutoff = int(now.timestamp()) - int(retention_seconds)
    pruned = (
        _validate_confirmed_revocations(confirmed_revocations, cutoff=cutoff, error_cls=ValueError)
        if supports_instant_revocation
        else {}
    )
    expires_at = now + timedelta(seconds=int(lifetime_seconds))
    unsigned: dict[str, Any] = {
        "version": NATS_REVOCATIONS_SIGNAL_VERSION,
        "installation": authority.installation,
        "key_id": authority.key_id,
        "sequence": int(sequence),
        "updated_at": format_timestamp(now),
        "expires_at": format_timestamp(expires_at),
        "supports_instant_revocation": supports_instant_revocation,
        "confirmed_revocations": {k: pruned[k] for k in sorted(pruned)},
    }
    signature = b64url(authority.private_key.sign(_canonical_signing_bytes(unsigned)))
    return {**unsigned, "signature": signature}


def write_nats_revocations_signal(
    path: Path,
    authority: AuthorityKeys,
    *,
    sequence: int,
    supports_instant_revocation: bool,
    confirmed_revocations: Mapping[str, int],
    now: datetime,
    retention_seconds: int = DEFAULT_SIGNAL_RETENTION_SECONDS,
    lifetime_seconds: int = DEFAULT_SIGNAL_LIFETIME_SECONDS,
) -> dict[str, Any]:
    """Sign and atomically write ``trust/nats-revocations.json`` as a mode ``0600`` private file."""

    document = sign_nats_revocations_signal(
        authority,
        sequence=sequence,
        supports_instant_revocation=supports_instant_revocation,
        confirmed_revocations=confirmed_revocations,
        now=now,
        retention_seconds=retention_seconds,
        lifetime_seconds=lifetime_seconds,
    )
    encoded = json.dumps(document, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode("utf-8")
    write_private_file(path, encoded)
    return document


def _resolve_trust_store(trust: Union[TrustStore, PersistentTrustStore]) -> TrustStore:
    store = getattr(trust, "store", trust)
    if not isinstance(store, TrustStore):
        raise TypeError("trust must be a TrustStore or PersistentTrustStore")
    return store


def _parse_signal_payload(raw: bytes) -> tuple[dict[str, Any], str]:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise NatsRevocationsSignalError("signal is not valid UTF-8 JSON") from exc
    if not isinstance(parsed, dict):
        raise NatsRevocationsSignalError("signal must be a JSON object")
    signature_text = parsed.get("signature")
    if not isinstance(signature_text, str) or not signature_text:
        raise NatsRevocationsSignalError("signal is missing a valid signature")
    unsigned = {k: v for k, v in parsed.items() if k != "signature"}
    if set(unsigned.keys()) != _EXPECTED_UNSIGNED_KEYS:
        raise NatsRevocationsSignalError("signal fields do not match schema")
    return unsigned, signature_text


def _parse_signal_timestamp(value: Any, *, field_name: str) -> datetime:
    if not isinstance(value, str):
        raise NatsRevocationsSignalError(f"signal {field_name} must be an ISO timestamp string")
    try:
        return parse_timestamp(value)
    except ValueError as exc:
        raise NatsRevocationsSignalError(f"signal {field_name} is invalid: {exc}") from exc


def _validate_signal_fields(unsigned: Mapping[str, Any], installation: str) -> VerifiedNatsRevocationsSignal:
    if not _is_strict_int(unsigned["version"]) or unsigned["version"] != NATS_REVOCATIONS_SIGNAL_VERSION:
        raise NatsRevocationsSignalError(f"unsupported signal version: {unsigned['version']!r}")
    doc_installation = unsigned["installation"]
    if not isinstance(doc_installation, str) or doc_installation != installation:
        raise NatsRevocationsSignalError(
            f"signal installation {doc_installation!r} does not match expected {installation!r}"
        )
    key_id = unsigned["key_id"]
    if not isinstance(key_id, str) or not key_id:
        raise NatsRevocationsSignalError("signal key_id must be a non-empty string")
    sequence = unsigned["sequence"]
    if not _is_strict_int(sequence) or sequence < 1:
        raise NatsRevocationsSignalError("signal sequence must be a positive integer")
    updated_at = _parse_signal_timestamp(unsigned["updated_at"], field_name="updated_at")
    expires_at = _parse_signal_timestamp(unsigned["expires_at"], field_name="expires_at")
    if expires_at <= updated_at:
        raise NatsRevocationsSignalError("signal expires_at must be after updated_at")
    supports_instant = unsigned["supports_instant_revocation"]
    if not isinstance(supports_instant, bool):
        raise NatsRevocationsSignalError("signal supports_instant_revocation must be a bool")
    raw_confirmed = unsigned["confirmed_revocations"]
    if not isinstance(raw_confirmed, dict):
        raise NatsRevocationsSignalError("signal confirmed_revocations must be a JSON object")
    confirmed = _validate_confirmed_revocations(raw_confirmed, error_cls=NatsRevocationsSignalError)
    return VerifiedNatsRevocationsSignal(
        installation=doc_installation,
        key_id=key_id,
        sequence=sequence,
        updated_at=updated_at,
        expires_at=expires_at,
        supports_instant_revocation=supports_instant,
        confirmed_revocations=confirmed,
    )


def _verify_signal_signature(
    unsigned: Mapping[str, Any],
    signature_text: str,
    *,
    trust: Union[TrustStore, PersistentTrustStore],
    installation: str,
    key_id: str,
) -> None:
    store = _resolve_trust_store(trust)
    if store.installation != installation:
        raise NatsRevocationsSignalError(
            f"trust store installation {store.installation!r} does not match expected {installation!r}"
        )
    anchor_key = store.authority_anchor_key(key_id)
    if anchor_key is None:
        raise NatsRevocationsSignalError(f"unknown authority anchor key_id {key_id!r} for installation {installation!r}")
    try:
        sig_bytes = b64url_decode(signature_text)
    except ValueError as exc:
        raise NatsRevocationsSignalError("signal signature is not valid base64url") from exc
    if len(sig_bytes) != 64:
        raise NatsRevocationsSignalError("signal signature length must be 64 bytes")
    try:
        anchor_key.verify(sig_bytes, _canonical_signing_bytes(unsigned))
    except InvalidSignature as exc:
        raise NatsRevocationsSignalError("signal signature verification failed") from exc


def verify_nats_revocations_signal(
    raw: bytes,
    trust: Union[TrustStore, PersistentTrustStore],
    installation: str,
) -> VerifiedNatsRevocationsSignal:
    """Parse and verify a raw NATS revocations signal document against ``trust``'s authority anchor keys."""

    unsigned, signature_text = _parse_signal_payload(raw)
    verified = _validate_signal_fields(unsigned, installation)
    _verify_signal_signature(
        unsigned,
        signature_text,
        trust=trust,
        installation=installation,
        key_id=verified.key_id,
    )
    return verified


def read_verified_nats_revocations_signal(
    path: Path,
    trust: Union[TrustStore, PersistentTrustStore],
    installation: str,
) -> VerifiedNatsRevocationsSignal:
    """Read ``path`` as a 0600 private file and verify its authority signature.

    Raises ``FileNotFoundError`` if the file does not exist and ``NatsRevocationsSignalError``
    if the file is non-private, unreadable, malformed, wrong-installation, or fails verification.
    """

    try:
        raw = read_private_file(path)
    except FileNotFoundError:
        raise
    except (NotAPrivateFile, OSError) as exc:
        raise NatsRevocationsSignalError(f"could not read private signal file {path}: {exc}") from exc
    return verify_nats_revocations_signal(raw, trust, installation)


class NatsRevocationsSignalReader:
    """Cached, fail-closed, monotonic reader for ``trust/nats-revocations.json``."""

    def __init__(
        self,
        path: Path,
        trust: Union[TrustStore, PersistentTrustStore],
        installation: str,
        *,
        clock: Callable[[], datetime] = _utc_now,
        state_path: Optional[Path] = None,
        logger: logging.Logger = _LOGGER,
        warning_throttle_seconds: float = _DEFAULT_WARNING_THROTTLE_SECONDS,
        monotonic: Any = time.monotonic,
    ) -> None:
        self.path = Path(path)
        self._trust = trust
        self._installation = installation
        self._clock = clock
        self._state_path = Path(state_path) if state_path is not None else None
        self._logger = logger
        self._warning_throttle_seconds = max(0.0, float(warning_throttle_seconds))
        self._monotonic = monotonic
        self._last_stat: Optional[tuple[int, int, int, int, int]] = None
        self._verified: Optional[VerifiedNatsRevocationsSignal] = None
        self._last_good: Optional[VerifiedNatsRevocationsSignal] = None
        self._highest_sequence: int = self._load_highest_sequence()
        self._last_warning_key: Optional[str] = None
        self._last_warning_at: float = 0.0

    def _load_highest_sequence(self) -> int:
        if self._state_path is None:
            return 0
        try:
            raw = read_private_file(self._state_path)
            doc = json.loads(raw.decode("utf-8"))
        except FileNotFoundError:
            return 0
        except (NotAPrivateFile, OSError, UnicodeDecodeError, ValueError):
            return 0
        if not isinstance(doc, dict) or doc.get("installation") != self._installation:
            return 0
        seq = doc.get("highest_sequence")
        if _is_strict_int(seq) and isinstance(seq, int) and seq > 0:
            return seq
        return 0

    def _save_highest_sequence(self, sequence: int) -> None:
        if self._state_path is None:
            return
        payload = json.dumps(
            {
                "version": NATS_REVOCATIONS_SIGNAL_VERSION,
                "installation": self._installation,
                "highest_sequence": int(sequence),
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        try:
            write_private_file(self._state_path, payload)
        except OSError as exc:
            self._warn_throttled(
                f"state_save:{type(exc).__name__}",
                "Could not persist NATS revocations signal high-water sequence. "
                "event=nats_revocations_signal_state_save_failed path=%s error=%s",
                self._state_path,
                exc,
            )

    def _is_fresh(self, signal: VerifiedNatsRevocationsSignal, now: datetime) -> bool:
        if now >= signal.expires_at:
            self._warn_throttled(
                f"expired:{signal.sequence}",
                "NATS revocations signal expired; failing closed to credential-lifetime wait. "
                "event=nats_revocations_signal_stale path=%s installation=%s expires_at=%s",
                self.path,
                self._installation,
                signal.expires_at.isoformat(),
            )
            return False
        if signal.updated_at > now + timedelta(seconds=CLOCK_SKEW_SECONDS):
            self._warn_throttled(
                f"future:{signal.sequence}",
                "NATS revocations signal updated_at is too far in the future; failing closed. "
                "event=nats_revocations_signal_future path=%s installation=%s updated_at=%s",
                self.path,
                self._installation,
                signal.updated_at.isoformat(),
            )
            return False
        return True

    def _warn_throttled(self, key: str, message: str, *args: Any) -> None:
        now = float(self._monotonic())
        if self._last_warning_key == key and (now - self._last_warning_at) < self._warning_throttle_seconds:
            return
        self._last_warning_key = key
        self._last_warning_at = now
        self._logger.warning(message, *args)

    def _refresh(self) -> bool:
        """Re-read and verify ``self.path`` if its file stat changed; return whether a new verified signal loaded."""

        try:
            st = os.lstat(self.path)
        except FileNotFoundError:
            self._verified = None
            self._last_stat = None
            self._warn_throttled(
                "missing",
                "NATS revocations signal file is missing; failing closed to credential-lifetime wait. "
                "event=nats_revocations_signal_missing path=%s installation=%s",
                self.path,
                self._installation,
            )
            return False
        except OSError as exc:
            self._verified = None
            self._last_stat = None
            self._warn_throttled(
                f"stat:{type(exc).__name__}",
                "Could not stat NATS revocations signal file; failing closed to credential-lifetime wait. "
                "event=nats_revocations_signal_invalid path=%s installation=%s error=%s",
                self.path,
                self._installation,
                exc,
            )
            return False

        stat_key = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino, st.st_mode)
        if stat_key == self._last_stat:
            return False

        try:
            signal = read_verified_nats_revocations_signal(self.path, self._trust, self._installation)
        except FileNotFoundError:
            self._verified = None
            self._last_stat = None
            self._warn_throttled(
                "missing",
                "NATS revocations signal file disappeared during read; failing closed to credential-lifetime wait. "
                "event=nats_revocations_signal_missing path=%s installation=%s",
                self.path,
                self._installation,
            )
            return False
        except NatsRevocationsSignalError as exc:
            self._verified = None
            self._last_stat = stat_key
            self._warn_throttled(
                f"invalid:{exc}",
                "NATS revocations signal file failed verification; failing closed to credential-lifetime wait. "
                "event=nats_revocations_signal_invalid path=%s installation=%s error=%s",
                self.path,
                self._installation,
                exc,
            )
            return False

        if signal.sequence < self._highest_sequence:
            self._verified = None
            self._last_stat = stat_key
            self._warn_throttled(
                f"rollback:{signal.sequence}:{self._highest_sequence}",
                "NATS revocations signal sequence rolled back; failing closed to credential-lifetime wait. "
                "event=nats_revocations_signal_rollback path=%s installation=%s sequence=%d highest_sequence=%d",
                self.path,
                self._installation,
                signal.sequence,
                self._highest_sequence,
            )
            return False

        if signal.sequence == self._highest_sequence and self._last_good is not None and signal != self._last_good:
            self._verified = None
            self._last_stat = stat_key
            self._warn_throttled(
                f"conflict:{signal.sequence}",
                "NATS revocations signal changed content without advancing sequence; failing closed. "
                "event=nats_revocations_signal_invalid path=%s installation=%s sequence=%d",
                self.path,
                self._installation,
                signal.sequence,
            )
            return False

        if not self._is_fresh(signal, self._clock()):
            self._verified = None
            self._last_stat = stat_key
            return False

        advanced = (self._verified is None) or (signal.sequence > self._highest_sequence)
        if signal.sequence > self._highest_sequence:
            self._highest_sequence = signal.sequence
            self._save_highest_sequence(signal.sequence)
        self._verified = signal
        self._last_good = signal
        self._last_stat = stat_key
        self._last_warning_key = None
        return advanced

    def changed(self) -> bool:
        """Whether a newer verified signal document was loaded since the previous check."""

        return self._refresh()

    def is_revoked(self, nats_public_key: str, *, min_revoke_until: Optional[int] = None) -> bool:
        """Whether ``nats_public_key`` is confirmed revoked in the latest fresh verified signal (fail-closed ``False``)."""

        self._refresh()
        if self._verified is None or not self._verified.supports_instant_revocation:
            return False
        if not self._is_fresh(self._verified, self._clock()):
            self._verified = None
            return False
        confirmed_until = self._verified.confirmed_revocations.get(nats_public_key)
        if confirmed_until is None:
            return False
        if min_revoke_until is not None and confirmed_until < int(min_revoke_until):
            return False
        return True
