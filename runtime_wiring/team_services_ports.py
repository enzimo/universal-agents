"""DPc lazy-delegating singleton adapters for ``team_services`` ports (CP6b)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any, Optional

from team_services._ports import TASK_ACTIVITY_READER_FACTORY_PORT
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.team_services import TaskActivityReaderProtocol


class _TaskActivityReaderFactoryAdapter:
    """Lazy-delegating DPc adapter for ``TaskActivityReaderFactoryPort`` (DP12 ``team_services.task_activity``)."""

    def create_task_activity_reader(
        self,
        *,
        team_id: str,
        held_records: Optional[Any] = None,
        access_requests: Optional[Any] = None,
        clock: Optional[Callable[[], datetime]] = None,
        logger: Optional[logging.Logger] = None,
        activity_max_len: Optional[int] = None,
    ) -> TaskActivityReaderProtocol:
        from team_services.task_activity import TaskActivityReader

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("held_records", held_records),
                ("access_requests", access_requests),
                ("clock", clock),
                ("logger", logger),
                ("activity_max_len", activity_max_len),
            )
            if v is not None
        }
        return TaskActivityReader(team_id=team_id, **optional_kwargs)


_TASK_ACTIVITY_READER_FACTORY_ADAPTER = _TaskActivityReaderFactoryAdapter()

TEAM_SERVICES_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    TASK_ACTIVITY_READER_FACTORY_PORT,
)


def bind_team_services_ports(kind: ProcessKind | None = None) -> None:
    """Bind ``team_services`` PortSlots required for ``kind`` (or all when ``kind`` is ``None``)."""
    if kind is None or kind in TASK_ACTIVITY_READER_FACTORY_PORT.required_for:
        TASK_ACTIVITY_READER_FACTORY_PORT.bind(_TASK_ACTIVITY_READER_FACTORY_ADAPTER)


__all__ = [
    "TEAM_SERVICES_PORT_SLOTS",
    "bind_team_services_ports",
]
