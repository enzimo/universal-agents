"""Cohesive cross-layer collaborator handles and factory ports for ``team_services`` (CP6b)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any, Optional, Protocol


class BlobServiceHandle(Protocol):
    """Narrow handle over ``team_services.blobs.BlobService`` for change-review attachment writes."""

    def put_and_register(
        self,
        data: bytes,
        *,
        team: str,
        owner_person_id: Optional[str],
        scope: str,
        content_type: str = ...,
        filename: str = ...,
        attachment_id: Optional[str] = None,
        task_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> Awaitable[Any]: ...


class TeamViewTaskWriterHandle(Protocol):
    """Narrow handle over ``team_services.team_view.TeamViewTaskWriter`` used by custody mutations."""

    @property
    def startup_reconciled(self) -> bool: ...

    def reconcile_startup(self) -> Awaitable[Any]: ...

    def sync_record(self, record: Any) -> Awaitable[Any]: ...

    def depart_person_entries(self, person_id: str) -> Awaitable[Any]: ...

    def flush_dirty_and_expired(self) -> Awaitable[Any]: ...


class PersonStandingStopperHandle(Protocol):
    """Narrow handle over ``team_services.tasks.TeamTaskStopper`` used during person departure."""

    def stop_for_person(
        self,
        person_id: str,
        *,
        command_id: str,
        reason: str,
        scrub_authority: bool = ...,
    ) -> Awaitable[list[dict[str, Any]]]: ...


class PersonStandingObjectivesHandle(Protocol):
    """Narrow handle over ``team_services.objectives.ObjectiveOperations`` used during person departure."""

    def stop_person_objectives(
        self,
        person_id: str,
        *,
        reason: str,
        run_id: str,
    ) -> Awaitable[tuple[int, list[str]]]: ...


class PersonDepartureCleanupHandle(Protocol):
    """Narrow handle over ``team_services.dead_letters.TeamPersonDepartureService``."""

    def delete_person_data(
        self,
        person_id: str,
        *,
        command_id: Optional[str] = None,
    ) -> Awaitable[list[str]]: ...


class ScheduleStoreLookupHandle(Protocol):
    """Narrow read/mutation handle over ``custom_agents.schedule_store.ScheduleStore``."""

    def list_scheduled_messages(self, *args: Any, **kwargs: Any) -> list[Any]: ...

    def remove(self, schedule_id: str, **kwargs: Any) -> Any: ...

    def update(self, candidate: Any, **kwargs: Any) -> Any: ...


class HeartbeatStoreDepartureHandle(Protocol):
    """Narrow handle over ``custom_agents.heartbeat_store.HeartbeatStore`` for person departure."""

    def start_new_source_conversations(self, source_id: str) -> Any: ...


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
    "PersonDepartureCleanupHandle",
    "PersonStandingObjectivesHandle",
    "PersonStandingStopperHandle",
    "ScheduleStoreLookupHandle",
    "TaskActivityReaderFactoryPort",
    "TaskActivityReaderProtocol",
    "TeamViewTaskWriterHandle",
]
