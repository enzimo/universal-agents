"""Cohesive cross-layer collaborator handles and factory ports for ``team_services`` (CP6b, C53)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from typing import Any, Optional, Protocol


class BlobServiceHandle(Protocol):
    """Narrow handle over ``team_services.blobs.BlobService`` for change-review attachment writes."""

    async def put_and_register(
        self,
        data: bytes,
        owner: Any,
        *,
        media_type: str,
        name: Optional[str] = None,
    ) -> dict[str, Any]: ...


class TeamViewTaskWriterHandle(Protocol):
    """Narrow handle over ``team_services.team_view.TeamViewTaskWriter`` used by custody mutations."""

    @property
    def startup_reconciled(self) -> bool: ...

    async def reconcile_startup(self, *, now: Optional[datetime] = None) -> tuple[int, int]: ...

    async def sync_record(
        self,
        record: Any,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> bool: ...

    async def flush_dirty_and_expired(self, *, now: Optional[datetime] = None) -> tuple[int, int]: ...


class PersonStandingStopperHandle(Protocol):
    """Narrow handle over ``team_services.tasks.TeamTaskStopper`` used during person departure."""

    async def stop_for_person(
        self,
        person_id: str,
        *,
        command_id: str,
        reason: str,
        scrub_authority: bool = True,
    ) -> list[dict[str, Any]]: ...


class PersonStandingObjectivesHandle(Protocol):
    """Narrow handle over ``team_services.objectives.ObjectiveOperations`` used during person departure."""

    async def stop_person_objectives(
        self,
        person_id: str,
        *,
        reason: str,
        command_id: str,
        actor_principal_id: str = "team_services",
    ) -> tuple[int, list[str]]: ...


class PersonDataDeleteReplyProtocol(Protocol):
    """Structured outcome returned by ``TeamPersonDepartureService.delete_person_data``."""

    @property
    def outcome(self) -> str: ...

    @property
    def owners_removed(self) -> int: ...

    @property
    def blobs_deleted(self) -> int: ...

    @property
    def blobs_kept(self) -> int: ...

    @property
    def dlq_copies_deleted(self) -> int: ...

    @property
    def dlq_copies_kept(self) -> int: ...

    @property
    def message(self) -> Optional[str]: ...


class PersonDepartureCleanupHandle(Protocol):
    """Narrow handle over ``team_services.dead_letters.TeamPersonDepartureService``."""

    async def delete_person_data(
        self,
        person_ref: str,
        *,
        delivery_refs: Collection[str] = (),
    ) -> PersonDataDeleteReplyProtocol: ...


class ScheduleStoreLookupHandle(Protocol):
    """Narrow read/mutation handle over ``custom_agents.schedule_store.ScheduleStore``."""

    def list_scheduled_messages(self, *, team_id: str) -> list[Any]: ...

    def all_rows(self) -> list[dict[str, Any]]: ...

    def get_scheduled_message(self, schedule_id: str) -> Any: ...

    def remove(
        self,
        schedule_id: str,
        *,
        system_mutation_permit: Any = None,
    ) -> bool: ...

    def update(
        self,
        candidate: Any,
        *,
        base: Any,
        system_mutation_permit: Any = None,
    ) -> Any: ...


class HeartbeatStoreDepartureHandle(Protocol):
    """Narrow handle over ``custom_agents.heartbeat_store.HeartbeatStore`` for person departure."""

    def start_new_source_conversations(self, source_id: str) -> int: ...


class TaskActivityReaderProtocol(Protocol):
    """Handle over ``team_services.task_activity.TaskActivityReader``."""

    def read_roots(
        self,
        trees: Sequence[Any],
        *,
        activity_max_len: Optional[int] = None,
    ) -> dict[str, Any]: ...

    def read_root(
        self,
        tree: Any,
        *,
        activity_max_len: Optional[int] = None,
    ) -> Any: ...


class TaskActivityReaderFactoryPort(Protocol):
    """Port implemented by ``team_services.task_activity`` (DP12) to build ``TaskActivityReader``."""

    def create_task_activity_reader(
        self,
        *,
        team_id: str,
        held_records: Optional[Any] = None,
        access_requests: Optional[Any] = None,
        clock: Optional[Callable[[], datetime]] = None,
        logger: Optional[logging.Logger] = None,
        activity_max_len: Optional[int] = None,
    ) -> TaskActivityReaderProtocol: ...


__all__ = [
    "BlobServiceHandle",
    "HeartbeatStoreDepartureHandle",
    "PersonDataDeleteReplyProtocol",
    "PersonDepartureCleanupHandle",
    "PersonStandingObjectivesHandle",
    "PersonStandingStopperHandle",
    "ScheduleStoreLookupHandle",
    "TaskActivityReaderFactoryPort",
    "TaskActivityReaderProtocol",
    "TeamViewTaskWriterHandle",
]
