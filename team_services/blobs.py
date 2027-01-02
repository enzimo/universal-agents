"""Team-services blob index, retention, immediate departure deletion, and orphan sweeping.

Owns ``blobs.register`` on ``svc.team`` plus startup recovery, departure deletion
(invoked by the unified ``team.delete_person_data`` handler), and periodic maintenance
for the team's objects in ``OBJ_UA1_BLOBS``:

- **CR-3 serialization:** One ``asyncio.Lock`` inside the single lock-holding
  ``team_services`` process serializes ownership registration against last-owner deletion,
  pending-delete retries, and unindexed metadata cleanup, while acquiring the lock per
  blob during batch sweeps so ``svc.team`` stays responsive (C07).
- **C01 startup and nuid safety:** ``prepare()`` retries durable
  ``protocol1_blob_pending_deletes`` before ``svc.team`` subscribes. Each pending delete
  records ``target_nuid`` before deleting so retries and concurrent registrations purge
  the exact departed/deleted chunk subject without touching newer live metadata under a
  fresh ``nuid``. Unindexed live metadata cleanup re-checks ``not has_owners`` under the
  lock and guards ``delete_blob`` with ``expected_seq`` and ``expected_nuid`` CAS.
- **C04 departed-person upload race:** If ``blobs.register`` refuses a disabled or
  removed person, it immediately removes any unindexed live metadata for
  ``{team}~{sha256}`` carrying that person's ``UA-Blob-Person`` header.
- **FA-6 sweep:** ``maintain()`` retries pending deletes, runs a safety-net pass for any
  departed person still indexed, expires owners past ``agent.blob_retention_days``, and
  runs ``sweep_orphan_chunks`` (which also sweeps chunks named only by ``deleted: true``
  markers).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional

from access_control.people_directory import PeopleDirectory, PersonNow
from custom_messages.contracts.access_v2 import PersonStanding
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, wire_optional
from custom_messages.wire.models import BlobsRegisterBody
from custom_transport.protocol1.blobs import (
    STREAM_NAME,
    BlobConcurrentWrite,
    BlobCorrupted,
    BlobError,
    BlobMetadata,
    BlobMetadataEntry,
    BlobOwner,
    BlobStoreFull,
    check_chunks_present,
    default_clock_skew_seconds,
    default_orphan_grace_seconds,
    delete_blob,
    get_blob,
    purge_blob_chunks_if_unreferenced,
    purge_blob_metadata_keep_last,
    put_blob,
    sha256_unpadded,
    stat_blob,
    sweep_orphan_chunks,
    validate_sha256,
    validate_team_id,
)
from custom_transport.protocol1.work_blobs import sha256_hex_from_b64url
from default_values import AGENT_DEFAULTS
from old_file_cleanup import remove_converted_document_cache, sweep_converted_documents
from storage.blob_index_repository import (
    AllowedRequestHolderRole,
    BlobIndexRepository,
    BlobOwnerConflict,
    BlobSizeMismatch,
    PendingBlobDelete,
    RequestTaskEndResult,
)
from storage.config import StorageSettings
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.protocol1_durable_types import OperationFamily

LEAD_HOST_ROLE = "lead_host"
BLOB_KINDS = ("blobs.register",)
SIDE_BY_SIDE_KINDS = frozenset(BLOB_KINDS)
MAX_PUT_REGISTER_ATTEMPTS = 3
_DEPARTED_STANDINGS = frozenset({PersonStanding.DISABLED, PersonStanding.REMOVED})
_SHORT_TEXT_MAX = 500


def _short_message(text: str) -> str:
    cleaned = text.strip() or "Blob operation failed."
    if len(cleaned) <= _SHORT_TEXT_MAX:
        return cleaned
    return cleaned[: _SHORT_TEXT_MAX - 3] + "..."


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


@dataclass(frozen=True)
class RegisterResult:
    """Outcome of ``BlobService.register``."""

    outcome: Literal["ok", "not_allowed", "runtime_error"]
    present: bool = False
    expires_at: Optional[datetime] = None
    message: Optional[str] = None


@dataclass(frozen=True)
class PersonDeleteResult:
    """Outcome of ``BlobService.delete_person``."""

    outcome: Literal["ok", "not_allowed", "runtime_error"]
    owners_removed: int = 0
    blobs_deleted: int = 0
    blobs_kept: int = 0
    message: Optional[str] = None


@dataclass(frozen=True)
class BlobMaintenanceReport:
    """Summary of one ``BlobService.maintain`` run."""

    pending_deletes_completed: int
    departed_people_cleaned: int
    expired_owners_removed: int
    expired_blobs_deleted: int
    orphan_chunks_purged: int
    unindexed_blobs_deleted: int


class BlobService:
    """Coordinates the persistent blob ownership index and ``OBJ_UA1_BLOBS`` mutations."""

    def __init__(
        self,
        *,
        repository: BlobIndexRepository,
        people: PeopleDirectory,
        js: Any,
        team_id: str,
        retention_days: int = AGENT_DEFAULTS.blob_retention_days.value,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: Optional[logging.Logger] = None,
        orphan_grace_seconds: Optional[int] = None,
        clock_skew_seconds: Optional[int] = None,
        converted_documents_dir: Optional[Path] = None,
    ) -> None:
        if retention_days < 1:
            raise ValueError(f"blob_retention_days must be at least 1, got {retention_days}")
        self._repository = repository
        self._people = people
        self._js = js
        self._team_id = validate_team_id(team_id)
        self._retention_days = int(retention_days)
        self._clock = clock
        self._logger = logger or logging.getLogger(__name__)
        self._orphan_grace_seconds = (
            default_orphan_grace_seconds() if orphan_grace_seconds is None else int(orphan_grace_seconds)
        )
        self._clock_skew_seconds = (
            default_clock_skew_seconds() if clock_skew_seconds is None else int(clock_skew_seconds)
        )
        self._converted_documents_dir = converted_documents_dir
        self._lock = asyncio.Lock()

    @property
    def team_id(self) -> str:
        return self._team_id

    @property
    def retention_days(self) -> int:
        return self._retention_days

    def close(self) -> None:
        self._repository.close()

    def shares_storage(self, other: StorageSettings) -> bool:
        """Whether this service's blob index repository shares the database in ``other``."""

        return self._repository.shares_storage(other)

    async def prepare(self) -> None:
        """Finish pending deletes and departed-person cleanup before ``svc.team`` subscribes (C01, F16)."""

        await self.retry_pending_deletes()
        await self._cleanup_departed_indexed_people()

    # -- registration & in-process put/get ---------------------------------------------------

    async def register(self, *, sha256: str, size: int, owner: BlobOwner) -> RegisterResult:
        """Verify standing, check live presence under ``_lock``, and commit ownership if live."""

        try:
            validated_sha = validate_sha256(sha256)
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ValueError(f"size must be a non-negative integer, got {size!r}")
        except ValueError as exc:
            return RegisterResult(outcome="not_allowed", message=_short_message(str(exc)))

        async with self._lock:
            if owner.person_ref is not None:
                refusal = await self._check_active_person_locked(validated_sha, owner.person_ref)
                if refusal is not None:
                    return refusal

            pending = await asyncio.to_thread(self._repository.get_pending_delete, self._team_id, validated_sha)
            meta = await self._safe_stat(validated_sha)

            if pending is not None:
                settled = await self._reconcile_pending_during_register_locked(validated_sha, pending, meta)
                if settled is not None:
                    return settled
                # Pending delete had an older target_nuid already purged and completed (C10), or was
                # target_nuid=None and reusable; proceed to validate meta before committing an owner.

            if meta is None or meta.deleted:
                return RegisterResult(outcome="ok", present=False)

            if await self._delete_departed_unindexed_if_needed_locked(validated_sha, meta):
                return RegisterResult(outcome="ok", present=False)

            if meta.size != size or not await check_chunks_present(self._js, meta):
                # Do not clear a target_nuid=None pending delete here (C10): no owner is being
                # indexed, so delete_person/expire_blobs must still delete the unowned blob.
                return RegisterResult(outcome="ok", present=False)

            return await self._commit_owner_locked(validated_sha, size, owner)

    async def put_and_register(
        self,
        data: bytes,
        owner: BlobOwner,
        *,
        media_type: str,
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        """In-process upload + CR-3 registration helper for ``team_services`` (e.g., Knowledge replies).

        Registers first (C04) so dedup hits take one lock pass and departed people are refused
        before uploading bytes. Chunk upload happens outside ``_lock``; retries on CR-3 races.
        """

        payload = bytes(data)
        sha256 = sha256_unpadded(payload)
        size = len(payload)

        def _make_ref() -> dict[str, Any]:
            ref: dict[str, Any] = {"sha256": sha256, "size": size, "media_type": media_type}
            if name is not None:
                ref["name"] = name
            return ref

        async def _try_register() -> bool:
            result = await self.register(sha256=sha256, size=size, owner=owner)
            if result.outcome == "not_allowed":
                raise PermissionError(result.message or "Blob registration was not allowed.")
            if result.outcome != "ok":
                raise BlobError(result.message or "Blob registration failed.")
            return result.present

        # Pre-check once before uploading so dedup hits and departed-person refusals avoid uploading bytes (F12).
        if await _try_register():
            return _make_ref()

        for _attempt in range(MAX_PUT_REGISTER_ATTEMPTS):
            await put_blob(self._js, self._team_id, payload, owner)
            if await _try_register():
                return _make_ref()

        raise BlobConcurrentWrite(
            f"Blob {self._team_id}~{sha256} could not be registered after {MAX_PUT_REGISTER_ATTEMPTS} attempts."
        )

    async def get(self, ref: Mapping[str, Any], *, max_bytes: Optional[int] = None) -> bytes:
        """Read and verify a blob referenced by a protocol 1 ``blob_ref`` mapping."""

        return await get_blob(
            self._js,
            self._team_id,
            str(ref["sha256"]),
            expected_size=int(ref["size"]),
            max_bytes=max_bytes,
        )

    async def exists(self, ref: Mapping[str, Any]) -> bool:
        """Lightweight metadata check that ``ref`` is still live and matches its declared size."""

        meta = await stat_blob(self._js, self._team_id, str(ref["sha256"]))
        return meta is not None and not meta.deleted and meta.size == int(ref["size"])

    def _evict_converted_cache_sync(self, sha256_b64: str) -> None:
        if self._converted_documents_dir is None:
            return
        try:
            hex_digest = sha256_hex_from_b64url(sha256_b64)
            remove_converted_document_cache(self._converted_documents_dir, hex_digest)
        except Exception as exc:
            self._logger.warning(
                "Could not evict converted-document cache for deleted blob. "
                "event=blob_converted_cache_evict_failed team=%s sha256=%s error=%s",
                self._team_id,
                sha256_b64,
                exc,
            )

    async def _evict_converted_cache(self, sha256_b64: str) -> None:
        if self._converted_documents_dir is None:
            return
        await asyncio.to_thread(self._evict_converted_cache_sync, sha256_b64)

    async def attachment_owned_by(self, ref: Mapping[str, Any], *, person_ref: str) -> bool:
        """Whether ``ref`` names a stored blob of its size that ``person_ref`` registered.

        ``tasks.steer`` checks a person's guidance attachments with it before accepting the
        guidance (``team_services.tasks``): the gateway uploads and registers them for the
        person (``upload_guidance_attachments``), so a reference to another person's blob,
        or to one that is gone, is refused there rather than by the holder later.
        """

        try:
            sha256 = validate_sha256(str(ref["sha256"]))
            size = int(ref["size"])
        except (KeyError, TypeError, ValueError):
            return False
        owners = await asyncio.to_thread(self._repository.list_owners, self._team_id, sha256)
        if not any(owner.person_ref == person_ref and owner.size_bytes == size for owner in owners):
            return False
        meta = await self._safe_stat(sha256)
        return meta is not None and not meta.deleted and meta.size == size

    # -- immediate person-departure deletion -------------------------------------------------

    async def delete_person(self, person_ref: str) -> PersonDeleteResult:
        """Remove a departed person's ownership rows and immediately delete unowned blobs (A4, F5, F17)."""

        async with self._lock:
            person = await asyncio.to_thread(self._people.person_by_ref, person_ref)
            if person is None:
                return PersonDeleteResult(
                    outcome="not_allowed",
                    message="The person reference is not known in this team.",
                )
            if person.standing not in _DEPARTED_STANDINGS:
                self._logger.warning(
                    "Refused blob deletion for a person who has not departed. "
                    "event=blob_delete_person_active_refused team=%s person_id=%s standing=%s",
                    self._team_id,
                    person.person_id,
                    person.describe(),
                )
                return PersonDeleteResult(
                    outcome="not_allowed",
                    message=f"Cannot delete blobs for a person whose standing is {person.describe()}.",
                )

            now = _utc(self._clock())
            removal = await asyncio.to_thread(
                self._repository.remove_person_owners,
                self._team_id,
                person_ref,
                now,
            )
            prior_pending = await asyncio.to_thread(
                self._repository.list_pending_deletes,
                self._team_id,
                person_ref=person_ref,
                include_unattributed=True,
            )

        # Combine newly unowned blobs, prior failed departure deletes, and unattributed pending deletes (F5).
        targets = sorted(set(removal.unowned_sha256s) | {item.sha256 for item in prior_pending})
        blobs_deleted, failed = await self._run_pending_delete_batch(
            targets,
            log_event="blob_person_delete_failed",
            log_detail=f" person_id={person.person_id}",
        )

        if failed:
            return PersonDeleteResult(
                outcome="runtime_error",
                owners_removed=removal.owners_removed,
                blobs_deleted=blobs_deleted,
                blobs_kept=len(removal.kept_sha256s),
                message=_short_message(
                    f"{failed} blob(s) could not be deleted from {STREAM_NAME} and remain queued for retry."
                ),
            )

        self._logger.info(
            "Processed departed person's blob ownership removal. "
            "event=blob_person_deleted team=%s person_id=%s owners_removed=%d blobs_deleted=%d blobs_kept=%d",
            self._team_id,
            person.person_id,
            removal.owners_removed,
            blobs_deleted,
            len(removal.kept_sha256s),
        )
        return PersonDeleteResult(
            outcome="ok",
            owners_removed=removal.owners_removed,
            blobs_deleted=blobs_deleted,
            blobs_kept=len(removal.kept_sha256s),
        )

    # -- retention expiry, pending-delete recovery, and FA-6 sweep ---------------------------

    async def _run_pending_delete_pass(
        self,
        targets: list[str],
        *,
        log_event: str,
        log_detail: str,
    ) -> tuple[int, int, list[str]]:
        """Run one pass over ``targets``, returning ``(deleted, failed, store_full_retries)``."""

        deleted = 0
        failed = 0
        store_full: list[str] = []
        for sha256 in targets:
            try:
                async with self._lock:
                    if await self._execute_pending_delete_locked(sha256):
                        deleted += 1
            except BlobStoreFull:
                store_full.append(sha256)
            except Exception:
                failed += 1
                self._logger.exception(
                    "Could not finish a pending blob delete; kept queued for retry. "
                    "event=%s team=%s sha256=%s%s",
                    log_event,
                    self._team_id,
                    sha256,
                    log_detail,
                )
        return deleted, failed, store_full

    async def _run_pending_delete_batch(
        self,
        targets: list[str] | tuple[str, ...],
        *,
        log_event: str,
        log_detail: str = "",
    ) -> tuple[int, int]:
        """Execute pending deletes per-blob, retrying ``BlobStoreFull`` items whenever earlier deletes freed room."""

        remaining = list(targets)
        deleted = 0
        failed = 0
        while remaining:
            pass_deleted, pass_failed, store_full = await self._run_pending_delete_pass(
                remaining, log_event=log_event, log_detail=log_detail
            )
            deleted += pass_deleted
            failed += pass_failed
            if not store_full:
                break
            if pass_deleted == 0:
                failed += len(store_full)
                for sha256 in store_full:
                    self._logger.error(
                        "Could not delete blob because %s is full; kept queued for retry. "
                        "event=%s stream=%s team=%s sha256=%s%s",
                        STREAM_NAME,
                        log_event,
                        STREAM_NAME,
                        self._team_id,
                        sha256,
                        log_detail,
                    )
                break
            remaining = store_full
        return deleted, failed

    async def mark_request_ended(
        self,
        request_id: str,
        *,
        ended_at: Optional[datetime] = None,
    ) -> int:
        """Start the retention countdown for every blob owned by ``request_id`` from ``ended_at`` (A5)."""

        clean_request = str(request_id or "").strip()
        if not clean_request:
            return 0
        end_utc = _utc(self._clock() if ended_at is None else ended_at)
        expires_at = end_utc + timedelta(days=self._retention_days)
        async with self._lock:
            updated = await asyncio.to_thread(
                self._repository.set_request_expiry,
                self._team_id,
                clean_request,
                expires_at,
            )
        if updated:
            self._logger.info(
                "Updated blob retention expiry after request ended. "
                "event=blob_request_ended team=%s request_id=%s owners_updated=%d expires_at=%s",
                self._team_id,
                clean_request,
                updated,
                format_timestamp(expires_at),
            )
        return updated

    async def record_request_task(
        self,
        *,
        root_task_id: str,
        request_id: str,
        allowed_holder_role: AllowedRequestHolderRole = "lead",
        recorded_at: Optional[datetime] = None,
        replay_admission: Optional[ReplayAdmission] = None,
    ) -> ReplayStatus:
        """Record ``root_task_id -> (request_id, allowed_holder_role)`` atomically with optional replay (C37)."""

        when = _utc(self._clock() if recorded_at is None else recorded_at)
        async with self._lock:
            return await asyncio.to_thread(
                self._repository.record_request_task,
                self._team_id,
                root_task_id=root_task_id,
                request_id=request_id,
                allowed_holder_role=allowed_holder_role,
                recorded_at_utc=when,
                replay_admission=replay_admission,
            )

    async def mark_request_ended_for_task(
        self,
        task_id: str,
        *,
        ended_at: Optional[datetime] = None,
        sender_is_lead: bool = False,
        sender_is_team_services: bool = False,
        replay_admission: Optional[ReplayAdmission] = None,
    ) -> RequestTaskEndResult:
        """Atomically verify sender authority, update request blob expiry, delete mapping, and record replay (C37, C38).

        Never guesses ``task_id`` as ``request_id`` when no mapping exists: logs
        ``event=blob_request_end_unmapped`` and leaves all blob owners unchanged.
        """

        clean_task = str(task_id or "").strip()
        end_utc = _utc(self._clock() if ended_at is None else ended_at)
        expires_at = end_utc + timedelta(days=self._retention_days)
        async with self._lock:
            result = await asyncio.to_thread(
                self._repository.end_request_for_task,
                self._team_id,
                root_task_id=clean_task,
                expires_at_utc=expires_at,
                sender_is_lead=sender_is_lead,
                sender_is_team_services=sender_is_team_services,
                replay_admission=replay_admission,
            )
        if result.outcome == "updated" and result.owners_updated:
            self._logger.info(
                "Updated blob retention expiry after root task ended. "
                "event=blob_request_ended team=%s task_id=%s request_id=%s owners_updated=%d expires_at=%s",
                self._team_id,
                clean_task,
                result.request_id,
                result.owners_updated,
                format_timestamp(expires_at),
            )
        elif result.outcome == "unmapped":
            self._logger.info(
                "Ignored terminal task.result copy for blob retention because no root-task mapping exists. "
                "event=blob_request_end_unmapped team=%s task_id=%s",
                self._team_id,
                clean_task or "-",
            )
        elif result.outcome == "unauthorized":
            self._logger.warning(
                "Refused to move blob retention expiry from an unauthorized task.result sender; "
                "keeping mapping and current expiry unchanged. "
                "event=blob_request_end_unauthorized_sender team=%s task_id=%s request_id=%s",
                self._team_id,
                clean_task,
                result.request_id or "-",
            )
        return result

    async def _cleanup_departed_indexed_people(self) -> int:
        """Safety net: delete blobs for any departed person still holding indexed owner rows."""

        departed_cleaned = 0
        indexed_refs = await asyncio.to_thread(self._repository.list_indexed_person_refs, self._team_id)
        for ref in indexed_refs:
            person = await asyncio.to_thread(self._people.person_by_ref, ref)
            if person is not None and person.standing in _DEPARTED_STANDINGS:
                res = await self.delete_person(ref)
                if res.outcome == "ok":
                    departed_cleaned += 1
        return departed_cleaned

    async def retry_pending_deletes(self) -> int:
        """Retry every queued pending delete, acquiring ``_lock`` per blob (C01, C07, F4)."""

        pending = await asyncio.to_thread(self._repository.list_pending_deletes, self._team_id)
        completed, _failed = await self._run_pending_delete_batch(
            [item.sha256 for item in pending],
            log_event="blob_pending_delete_failed",
        )
        return completed

    async def expire_blobs(self) -> tuple[int, int]:
        """Remove owners past ``expires_at_utc``, prune stale root-task mappings, and delete unowned blobs (C07, C37, F4)."""

        now = _utc(self._clock())
        mapping_cutoff = now - timedelta(days=self._retention_days)
        async with self._lock:
            owners_removed, unowned = await asyncio.to_thread(
                self._repository.remove_expired_owners,
                self._team_id,
                now,
            )
            await asyncio.to_thread(
                self._repository.prune_expired_request_tasks,
                self._team_id,
                mapping_cutoff,
            )

        deleted, _failed = await self._run_pending_delete_batch(
            unowned,
            log_event="blob_expire_delete_failed",
        )

        if owners_removed or deleted:
            self._logger.info(
                "Expired blob ownership records. event=blob_retention_expired "
                "team=%s owners_removed=%d blobs_deleted=%d",
                self._team_id,
                owners_removed,
                deleted,
            )
        return owners_removed, deleted

    async def maintain(self) -> BlobMaintenanceReport:
        """Run startup/periodic maintenance: pending deletes, departed safety net, expiry, and FA-6 sweep."""

        pending_completed = await self.retry_pending_deletes()
        departed_cleaned = await self._cleanup_departed_indexed_people()
        expired_owners, expired_deleted = await self.expire_blobs()

        now = _utc(self._clock())
        sweep = await sweep_orphan_chunks(
            self._js,
            now=now,
            grace_seconds=self._orphan_grace_seconds,
            clock_skew_seconds=self._clock_skew_seconds,
        )
        if sweep.purged_chunk_subjects:
            pending_completed += await self.retry_pending_deletes()
        unindexed_deleted = await self._cleanup_unindexed_metadata(sweep.metadata_entries, now=now)
        await self._sweep_deleted_converted_caches(sweep.metadata_entries)
        await self._sweep_expired_converted_documents(now=now)

        return BlobMaintenanceReport(
            pending_deletes_completed=pending_completed,
            departed_people_cleaned=departed_cleaned,
            expired_owners_removed=expired_owners,
            expired_blobs_deleted=expired_deleted,
            orphan_chunks_purged=len(sweep.purged_chunk_subjects),
            unindexed_blobs_deleted=unindexed_deleted,
        )

    async def _sweep_deleted_converted_caches(
        self, entries: tuple[BlobMetadataEntry, ...]
    ) -> None:
        """Evict any lingering converted-document cache for blobs whose metadata is tombstoned."""

        if self._converted_documents_dir is None:
            return
        deleted_shas = sorted(
            {
                entry.sha256
                for entry in entries
                if entry.team == self._team_id
                and entry.sha256 is not None
                and entry.metadata is not None
                and entry.metadata.deleted
            }
        )
        for sha256 in deleted_shas:
            await self._evict_converted_cache(sha256)

    def _sweep_expired_converted_documents_sync(self, moment: float) -> None:
        if self._converted_documents_dir is None:
            return
        try:
            sweep_converted_documents(self._converted_documents_dir, now=moment)
        except Exception as exc:
            self._logger.warning(
                "Could not sweep expired converted-document caches or abandoned staging folders. "
                "event=blob_converted_cache_sweep_failed team=%s error=%s",
                self._team_id,
                exc,
            )

    async def _sweep_expired_converted_documents(self, *, now: datetime) -> None:
        """Prune expired converted-document caches and abandoned staging folders independent of the maintenance schedule."""

        if self._converted_documents_dir is None:
            return
        await asyncio.to_thread(self._sweep_expired_converted_documents_sync, now.timestamp())

    # -- internal locked helpers -------------------------------------------------------------

    async def _safe_stat(self, sha256: str) -> Optional[BlobMetadata]:
        try:
            return await stat_blob(self._js, self._team_id, sha256)
        except BlobCorrupted as exc:
            self._logger.warning(
                "Stored blob metadata failed validation. event=blob_metadata_corrupted "
                "team=%s sha256=%s error=%s",
                self._team_id,
                sha256,
                exc,
            )
            return None

    async def _is_person_departed(self, person_ref: str) -> bool:
        person = await asyncio.to_thread(self._people.person_by_ref, person_ref)
        return person is not None and person.standing in _DEPARTED_STANDINGS

    async def _commit_owner_locked(self, sha256: str, size: int, owner: BlobOwner) -> RegisterResult:
        now = _utc(self._clock())
        expires_at = now + timedelta(days=self._retention_days)
        try:
            record = await asyncio.to_thread(
                self._repository.register_owner,
                team_id=self._team_id,
                sha256=sha256,
                owner_kind=owner.owner_kind,
                owner_id=owner.owner_id,
                person_ref=owner.person_ref,
                size_bytes=size,
                registered_at_utc=now,
                expires_at_utc=expires_at,
                clear_pending_delete=True,
            )
        except BlobSizeMismatch as exc:
            self._logger.warning(
                "Refused blob registration with conflicting byte size. "
                "event=blob_register_size_mismatch team=%s sha256=%s error=%s",
                self._team_id,
                sha256,
                exc,
            )
            return RegisterResult(outcome="not_allowed", message=_short_message(str(exc)))
        except BlobOwnerConflict as exc:
            self._logger.warning(
                "Refused blob registration with conflicting person on existing owner key. "
                "event=blob_register_owner_conflict team=%s sha256=%s error=%s",
                self._team_id,
                sha256,
                exc,
            )
            return RegisterResult(outcome="not_allowed", message=_short_message(str(exc)))
        return RegisterResult(outcome="ok", present=True, expires_at=record.expires_at_utc)

    async def _delete_departed_unindexed_if_needed_locked(self, sha256: str, meta: BlobMetadata) -> bool:
        """Delete an unindexed live blob uploaded by a departed person durably (C04, C11)."""

        if meta.person_ref is None:
            return False
        if await asyncio.to_thread(self._repository.has_owners, self._team_id, sha256):
            return False
        if not await self._is_person_departed(meta.person_ref):
            return False
        await self._queue_and_delete_departed_unindexed_locked(sha256, meta)
        return True

    async def _queue_and_delete_departed_unindexed_locked(self, sha256: str, meta: BlobMetadata) -> bool:
        """Queue a durable target_nuid pending delete before deleting a freshly verified departed upload (C11, F1, F3)."""

        existing = await asyncio.to_thread(self._repository.get_pending_delete, self._team_id, sha256)
        if existing is not None and existing.target_nuid is not None and existing.target_nuid != meta.nuid:
            await purge_blob_chunks_if_unreferenced(self._js, existing.target_nuid)
            await asyncio.to_thread(
                self._repository.complete_pending_delete,
                self._team_id,
                sha256,
                expected_nuid=existing.target_nuid,
            )
        await asyncio.to_thread(
            self._repository.queue_pending_delete,
            self._team_id,
            sha256,
            requested_at_utc=_utc(self._clock()),
            reason="person_departed",
            target_nuid=meta.nuid,
            person_ref=meta.person_ref,
        )
        return await self._delete_target_nuid_locked(sha256, meta.nuid, meta)

    async def _check_active_person_locked(self, sha256: str, person_ref: str) -> Optional[RegisterResult]:
        person: Optional[PersonNow] = await asyncio.to_thread(self._people.person_by_ref, person_ref)
        if person is None:
            return RegisterResult(
                outcome="not_allowed",
                message="The person reference is not known in this team.",
            )
        if person.active:
            return None

        # C04/C11: If a departed person raced an upload before registration was refused, record a
        # durable pending delete for meta.nuid and immediately delete the unindexed live blob.
        if not await asyncio.to_thread(self._repository.has_owners, self._team_id, sha256):
            meta = await self._safe_stat(sha256)
            if meta is not None and not meta.deleted and meta.person_ref == person_ref:
                try:
                    await self._queue_and_delete_departed_unindexed_locked(sha256, meta)
                    self._logger.info(
                        "Deleted unindexed blob uploaded by a departed person during refused registration. "
                        "event=blob_departed_raced_upload_deleted team=%s person_id=%s sha256=%s nuid=%s",
                        self._team_id,
                        person.person_id,
                        sha256,
                        meta.nuid,
                    )
                except Exception:
                    self._logger.exception(
                        "Could not finish deleting unindexed blob uploaded by a departed person; "
                        "pending delete stays queued for retry. "
                        "event=blob_departed_raced_upload_delete_failed team=%s person_id=%s sha256=%s",
                        self._team_id,
                        person.person_id,
                        sha256,
                    )
        return RegisterResult(
            outcome="not_allowed",
            message=f"The person is {person.describe()} in this team.",
        )

    async def _reconcile_pending_during_register_locked(
        self,
        sha256: str,
        pending: PendingBlobDelete,
        meta: Optional[BlobMetadata],
    ) -> Optional[RegisterResult]:
        """Reconcile an existing pending delete before evaluating ``meta`` for registration (C01, C10, C11).

        Returns a ``RegisterResult`` if registration should return immediately (``present=False``),
        or ``None`` if live metadata may proceed to normal validation and owner registration.
        """

        if pending.target_nuid is not None:
            return await self._reconcile_known_nuid_during_register_locked(sha256, pending.target_nuid, meta)
        return await self._reconcile_unknown_nuid_during_register_locked(sha256, pending, meta)

    async def _reconcile_known_nuid_during_register_locked(
        self,
        sha256: str,
        target_nuid: str,
        meta: Optional[BlobMetadata],
    ) -> Optional[RegisterResult]:
        if meta is None:
            await purge_blob_chunks_if_unreferenced(self._js, target_nuid)
            await self._evict_converted_cache(sha256)
            await asyncio.to_thread(
                self._repository.complete_pending_delete,
                self._team_id,
                sha256,
                expected_nuid=target_nuid,
            )
            return RegisterResult(outcome="ok", present=False)
        if meta.deleted:
            await purge_blob_chunks_if_unreferenced(self._js, target_nuid)
            if meta.nuid != target_nuid:
                await purge_blob_chunks_if_unreferenced(self._js, meta.nuid)
            await purge_blob_metadata_keep_last(self._js, self._team_id, sha256)
            await self._evict_converted_cache(sha256)
            await asyncio.to_thread(
                self._repository.complete_pending_delete,
                self._team_id,
                sha256,
                expected_nuid=target_nuid,
            )
            return RegisterResult(outcome="ok", present=False)
        if meta.nuid == target_nuid:
            await self._delete_target_nuid_locked(sha256, target_nuid, meta)
            return RegisterResult(outcome="ok", present=False)
        # Newer live metadata exists under a fresh nuid: purge the old nuid's chunks and complete
        # its pending delete immediately (C10), then let normal validation evaluate the live blob.
        await purge_blob_chunks_if_unreferenced(self._js, target_nuid)
        await asyncio.to_thread(
            self._repository.complete_pending_delete,
            self._team_id,
            sha256,
            expected_nuid=target_nuid,
        )
        return None

    async def _reconcile_unknown_nuid_during_register_locked(
        self,
        sha256: str,
        pending: PendingBlobDelete,
        meta: Optional[BlobMetadata],
    ) -> Optional[RegisterResult]:
        if meta is None:
            await self._evict_converted_cache(sha256)
            await asyncio.to_thread(self._repository.complete_pending_delete, self._team_id, sha256)
            return RegisterResult(outcome="ok", present=False)
        if meta.deleted:
            await purge_blob_chunks_if_unreferenced(self._js, meta.nuid)
            await purge_blob_metadata_keep_last(self._js, self._team_id, sha256)
            await self._evict_converted_cache(sha256)
            await asyncio.to_thread(self._repository.complete_pending_delete, self._team_id, sha256)
            return RegisterResult(outcome="ok", present=False)
        if (
            pending.reason == "person_departed"
            and meta.person_ref is not None
            and await self._is_person_departed(meta.person_ref)
        ):
            await asyncio.to_thread(
                self._repository.set_pending_delete_nuid, self._team_id, sha256, meta.nuid
            )
            await self._delete_target_nuid_locked(sha256, meta.nuid, meta)
            return RegisterResult(outcome="ok", present=False)
        return None

    async def _execute_pending_delete_locked(self, sha256: str) -> bool:
        """Execute one pending delete under ``_lock``, protecting newer live nuids (C01)."""

        pending = await asyncio.to_thread(self._repository.get_pending_delete, self._team_id, sha256)
        if pending is None:
            return False

        # Re-check ownership under _lock: a new owner may have registered while waiting for _lock.
        if await asyncio.to_thread(self._repository.has_owners, self._team_id, sha256):
            if pending.target_nuid is not None:
                meta = await self._safe_stat(sha256)
                if meta is None or meta.deleted or meta.nuid != pending.target_nuid:
                    await purge_blob_chunks_if_unreferenced(self._js, pending.target_nuid)
            await asyncio.to_thread(
                self._repository.complete_pending_delete,
                self._team_id,
                sha256,
                expected_nuid=pending.target_nuid,
            )
            return False

        meta = await self._safe_stat(sha256)
        if pending.target_nuid is not None:
            return await self._finish_known_nuid_delete_locked(sha256, pending.target_nuid, meta)

        if meta is None:
            await self._evict_converted_cache(sha256)
            await asyncio.to_thread(self._repository.complete_pending_delete, self._team_id, sha256)
            return False

        # Record the exact nuid durably BEFORE publishing the deleted marker so a crash after the
        # marker (or after a concurrent overwrite) still purges this exact nuid without touching newer ones.
        target_nuid = meta.nuid
        await asyncio.to_thread(self._repository.set_pending_delete_nuid, self._team_id, sha256, target_nuid)
        return await self._delete_target_nuid_locked(sha256, target_nuid, meta)

    async def _finish_known_nuid_delete_locked(
        self,
        sha256: str,
        target_nuid: str,
        meta: Optional[BlobMetadata],
    ) -> bool:
        if meta is None or meta.nuid != target_nuid:
            # Either already absent, or a new upload replaced metadata with a fresh nuid:
            # purge only the old target_nuid's chunks (if unreferenced) and never touch newer live metadata.
            await purge_blob_chunks_if_unreferenced(self._js, target_nuid)
            if meta is None or meta.deleted:
                await self._evict_converted_cache(sha256)
            await asyncio.to_thread(
                self._repository.complete_pending_delete,
                self._team_id,
                sha256,
                expected_nuid=target_nuid,
            )
            return True
        return await self._delete_target_nuid_locked(sha256, target_nuid, meta)

    async def _delete_target_nuid_locked(
        self,
        sha256: str,
        target_nuid: str,
        meta: BlobMetadata,
    ) -> bool:
        try:
            result = await delete_blob(
                self._js,
                self._team_id,
                sha256,
                expected_seq=meta.seq,
                expected_nuid=target_nuid,
            )
        except BlobConcurrentWrite:
            # Another writer moved the metadata subject after we read meta.seq. Every new upload uses
            # a fresh nuid, so re-read and purge target_nuid's chunks if no live metadata references it.
            latest = await self._safe_stat(sha256)
            if latest is None or latest.deleted or latest.nuid != target_nuid:
                await purge_blob_chunks_if_unreferenced(self._js, target_nuid)
                if latest is not None and latest.deleted and latest.nuid == target_nuid:
                    await purge_blob_metadata_keep_last(self._js, self._team_id, sha256)
                if latest is None or latest.deleted:
                    await self._evict_converted_cache(sha256)
                await asyncio.to_thread(
                    self._repository.complete_pending_delete,
                    self._team_id,
                    sha256,
                    expected_nuid=target_nuid,
                )
                return True
            raise

        await self._evict_converted_cache(sha256)
        await asyncio.to_thread(
            self._repository.complete_pending_delete,
            self._team_id,
            sha256,
            expected_nuid=target_nuid,
        )
        return result.deleted

    async def _cleanup_unindexed_metadata(
        self,
        entries: tuple[BlobMetadataEntry, ...],
        *,
        now: datetime,
    ) -> int:
        """Delete unindexed live metadata for this team when old (> grace+skew) or owned by a departed person.

        Guarded per C01: re-checks ``not has_owners`` under ``_lock`` and passes ``expected_seq``
        and ``expected_nuid`` CAS to ``delete_blob`` so a newly registered blob is never deleted.
        """

        cutoff = now - timedelta(seconds=self._orphan_grace_seconds + self._clock_skew_seconds)
        deleted = 0
        for entry in entries:
            if await self._cleanup_unindexed_entry(entry, cutoff=cutoff):
                deleted += 1
        if deleted:
            self._logger.info(
                "Cleaned up unindexed live blob metadata. event=blob_unindexed_metadata_cleaned "
                "team=%s deleted=%d",
                self._team_id,
                deleted,
            )
        return deleted

    async def _cleanup_unindexed_entry(self, entry: BlobMetadataEntry, *, cutoff: datetime) -> bool:
        if (
            entry.team != self._team_id
            or entry.sha256 is None
            or entry.metadata is None
            or entry.metadata.deleted
        ):
            return False
        pre_departed = (
            entry.metadata.person_ref is not None
            and await self._is_person_departed(entry.metadata.person_ref)
        )
        too_old = entry.timestamp is not None and _utc(entry.timestamp) < cutoff
        if not pre_departed and not too_old:
            return False

        async with self._lock:
            return await self._cleanup_unindexed_entry_locked(
                entry.sha256, entry.seq, entry.metadata.nuid, too_old=too_old
            )

    async def _cleanup_unindexed_entry_locked(
        self, sha256: str, expected_seq: int, expected_nuid: str, *, too_old: bool
    ) -> bool:
        if await asyncio.to_thread(self._repository.has_owners, self._team_id, sha256):
            return False
        if await asyncio.to_thread(self._repository.get_pending_delete, self._team_id, sha256) is not None:
            return False
        latest = await self._safe_stat(sha256)
        if latest is None or latest.deleted or latest.seq != expected_seq or latest.nuid != expected_nuid:
            return False
        departed = latest.person_ref is not None and await self._is_person_departed(latest.person_ref)
        if not departed and not too_old:
            return False
        try:
            if departed:
                return await self._queue_and_delete_departed_unindexed_locked(sha256, latest)
            res = await delete_blob(
                self._js,
                self._team_id,
                sha256,
                expected_seq=latest.seq,
                expected_nuid=latest.nuid,
            )
            if res.deleted:
                await self._evict_converted_cache(sha256)
            return res.deleted
        except BlobConcurrentWrite:
            return False
        except Exception:
            self._logger.exception(
                "Could not delete unindexed live blob during maintenance. "
                "event=blob_unindexed_cleanup_failed team=%s sha256=%s seq=%d nuid=%s",
                self._team_id,
                sha256,
                expected_seq,
                expected_nuid,
            )
            return False


class BlobOperations:
    """Protocol 1 ``svc.team`` operation family for ``blobs.register``."""

    def __init__(
        self,
        service: BlobService,
        people: PeopleDirectory,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._service = service
        self._people = people
        self._logger = logger or logging.getLogger(__name__)

    @property
    def service(self) -> BlobService:
        return self._service

    def handlers(self) -> dict[str, Callable[[VerifiedFrame], Any]]:
        return {
            "blobs.register": self.handle_register,
        }

    def family(self) -> OperationFamily:
        return OperationFamily(
            self.handlers(),
            side_by_side=SIDE_BY_SIDE_KINDS,
            upkeep=self._maintain,
            close=self._service.close,
            prepare=self._service.prepare,
        )

    async def _maintain(self) -> None:
        await self._service.maintain()

    async def handle_register(self, verified: VerifiedFrame) -> dict[str, Any]:
        body = verified.require_body(BlobsRegisterBody)
        raw_owner = body.owner
        owner_type = raw_owner.type
        person_ref = wire_optional(body.person)
        try:
            if owner_type == "request":
                owner = BlobOwner(request_id=str(raw_owner.request_id), person_ref=person_ref)
            elif owner_type == "agent":
                owner = BlobOwner(agent_id=str(raw_owner.agent_id), person_ref=person_ref)
            else:
                return {"outcome": "not_allowed", "message": f"Unsupported blob owner type: {owner_type!r}."}
        except ValueError as exc:
            return {"outcome": "not_allowed", "message": _short_message(str(exc))}

        try:
            result = await self._service.register(
                sha256=body.sha256,
                size=int(body.size),
                owner=owner,
            )
        except Exception as exc:
            self._logger.exception(
                "Blob registration failed unexpectedly. event=blob_register_failed team=%s sha256=%s",
                self._service.team_id,
                body.sha256,
            )
            return {"outcome": "runtime_error", "message": _short_message(f"Blob registration failed: {exc}")}

        if result.outcome == "ok":
            reply: dict[str, Any] = {"outcome": "ok", "present": result.present}
            if result.present and result.expires_at is not None:
                reply["expires_at"] = format_timestamp(result.expires_at)
            return reply
        return {"outcome": result.outcome, "message": _short_message(result.message or "Blob registration refused.")}


__all__ = [
    "BLOB_KINDS",
    "LEAD_HOST_ROLE",
    "MAX_PUT_REGISTER_ATTEMPTS",
    "SIDE_BY_SIDE_KINDS",
    "BlobMaintenanceReport",
    "BlobOperations",
    "BlobService",
    "PersonDeleteResult",
    "RegisterResult",
]
