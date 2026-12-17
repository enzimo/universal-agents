"""Role Protocols for TaskManager and its lifecycle callback registry."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Protocol


class TaskLookup(Protocol):
    """Read-only lookup operations on a task manager."""

    @property
    def db_path(self) -> str: ...
    @property
    def task_archive_repository(self) -> Any: ...
    @property
    def current_task_id(self) -> str | None: ...
    def get_task_info(self, task_id: str) -> Any: ...
    def get_task_from_db(
        self,
        task_id: str,
        *,
        owner_agent_id: str | None = None,
        owner_canonical_user_id: str | None = None,
        include_all_agents: bool = False,
    ) -> dict[str, Any] | None: ...
    def get_top_level_task_id(self, task_id: str | None) -> str | None: ...
    def get_top_level_task_infos(self) -> list[Any]: ...
    def get_execution_graph_task_infos(self, task_id: str) -> list[Any]: ...
    def get_locally_executable_task_infos(self) -> list[Any]: ...
    def get_pending_recoverable_pause(self, task_id: str) -> Any: ...


class TaskQueueStats(Protocol):
    """Queue depth, lane configuration, and backlog inspection on a task manager."""

    parallel_lanes_enabled: bool
    operations_runtime: Any

    def get_root_task_queue_positions(self) -> dict[str, int]: ...
    def get_tracked_top_level_task_count(self) -> int: ...
    def get_waiting_top_level_task_count(self) -> int: ...
    def get_max_queued_top_level_tasks(self) -> int: ...
    def check_queue_backlog_warning(self) -> None: ...


class TaskStatePredicates(Protocol):
    """State classification predicates and runtime state containers on a task manager."""

    @property
    def task_state(self) -> Any: ...
    @property
    def execution_state(self) -> Any: ...
    @staticmethod
    def is_executing_state(state: Any) -> bool: ...
    @staticmethod
    def is_runnable_state(state: Any) -> bool: ...
    @staticmethod
    def is_terminal_state(state: Any) -> bool: ...
    def is_waiting_on_task_query(self, parent_task_id: str) -> bool: ...
    def is_locally_executable_task(self, task_id: str) -> bool: ...
    def has_pending_subtasks(self, parent_task_id: str) -> bool: ...


class TaskCommands(Protocol):
    """State-mutating task queue, history, and terminalization commands."""

    @property
    def logger(self) -> logging.Logger: ...
    def enqueue_task(self, task_id: str, *, front: bool = False) -> bool: ...
    def update_main_task_state(self, task_id: str, new_state: Any, timestamp: str) -> bool: ...
    def append_history_entry(
        self,
        task_id: str,
        summary: str,
        *,
        source: Any = ...,
        entry_type: Any = ...,
        importance: Any = ...,
        timestamp: str | None = None,
        agent_name: str | None = None,
        agent_id: str | None = None,
        related_task_id: str | None = None,
        plan_step_id: str | None = None,
        tracks_to_plan: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> Any: ...
    def mark_terminal_requester_notified(
        self, task_id: str, *, clear_awaiting_custody: bool = False
    ) -> None: ...
    def record_execution_graph_cancelled(
        self,
        *,
        root_task_id: str,
        task_ids: list[str],
        canonical_user_id: str | None,
        command_id: str,
        reason: str,
        cancelled_at: str,
    ) -> None: ...
    def finish_task_terminalization(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        timestamp: str | None = None,
        review_objective: bool = True,
        spaced_pass: bool = False,
        defer_archive_until_notified: bool = False,
    ) -> Any: ...
    def build_history_entry(
        self,
        summary: str,
        *,
        source: Any = ...,
        entry_type: Any = ...,
        importance: Any = ...,
        timestamp: str | None = None,
        agent_name: str | None = None,
        agent_id: str | None = None,
        related_task_id: str | None = None,
        plan_step_id: str | None = None,
        tracks_to_plan: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> Any: ...
    def take_main_slot(self, task_id: str, timestamp: str) -> None: ...


class TaskPlanLinks(Protocol):
    """Read-only view of plan and objective coordinators and link state on a task manager."""

    @property
    def plan_coordinator(self) -> Any: ...
    @property
    def objective_coordinator(self) -> Any: ...
    @property
    def plan_state(self) -> Any: ...
    @property
    def objective_state(self) -> Any: ...
    @property
    def identity(self) -> Any: ...


class TaskLifecycleCallbacks(Protocol):
    """In-process task lifecycle callback registration and isolated execution (C11)."""

    def add_archive_callback(self, callback: Callable[[str, str], None]) -> None: ...
    def run_archive_callbacks(
        self, task_id: str, status: str, *, logger: logging.Logger | None = None
    ) -> None: ...
    def add_custody_confirmed_callback(self, callback: Callable[[str], None]) -> None: ...
    def run_custody_confirmed_callbacks(
        self, task_id: str, *, logger: logging.Logger | None = None
    ) -> None: ...
    def add_terminal_callback(self, callback: Callable[[str, Any, str], None]) -> None: ...
    def run_terminal_callbacks(
        self, task_id: str, state: Any, timestamp: str, *, logger: logging.Logger | None = None
    ) -> None: ...
    def add_release_callback(self, callback: Callable[[str, str | None], None]) -> None: ...
    def run_release_callbacks(
        self, task_id: str, replacement_agent_id: str | None, *, logger: logging.Logger | None = None
    ) -> None: ...


class TaskLifecycleCallbackHost(Protocol):
    """Narrow task-manager view used by lifecycle callback and lineage helpers."""

    @property
    def lifecycle_callbacks(self) -> TaskLifecycleCallbacks: ...
    @property
    def archived_lineage(self) -> Any: ...
    @property
    def logger(self) -> logging.Logger: ...
    @property
    def identity(self) -> Any: ...
