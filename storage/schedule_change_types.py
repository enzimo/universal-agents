"""Pure schedule-change request, prepared-change, and constant models (DS)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import re
from types import MappingProxyType
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import (
    ScheduleCapabilityRequirementsV1,
    ScheduleWorkerPolicySpecV1,
)
from storage.schedule_permits import (
    ScheduleMutationOperation,
    ScheduleMutationPermit,
    is_system_managed_schedule,
    schedule_control_state_digest,
    schedule_mutation_digest,
    schedule_reviewed_change_digest,
    schedule_reviewed_state_digest,
)

ScheduleAction = Literal["update", "pause", "resume", "disable", "remove"]
ConfigureWorkerAction = Literal["configure_worker"]
CONFIGURE_WORKER_ACTION: ConfigureWorkerAction = "configure_worker"
_OPERATIONS: Mapping[str, ScheduleMutationOperation] = MappingProxyType(
    {
        "update": ScheduleMutationOperation.UPDATE,
        "pause": ScheduleMutationOperation.PAUSE,
        "resume": ScheduleMutationOperation.RESUME,
        "disable": ScheduleMutationOperation.DISABLE,
        "remove": ScheduleMutationOperation.DELETE,
        CONFIGURE_WORKER_ACTION: ScheduleMutationOperation.UPDATE,
    }
)
# The result field that says whether each action took effect (the tools'
# long-standing result shape).
RESULT_FLAGS: Mapping[str, str] = MappingProxyType(
    {
        "update": "updated",
        "pause": "paused",
        "resume": "resumed",
        "disable": "disabled",
        "remove": "removed",
        CONFIGURE_WORKER_ACTION: "configured",
    }
)
SCHEDULE_NOT_FOUND = "schedule not found"
REPORT_KEY = "_report"  # before/after snapshots for the tools' manager report; never shown
# The version of a schedule the tools show (list_scheduled_jobs, every change's
# result) and every change sends back as expected_record_digest.
RECORD_DIGEST_KEY = "record_digest"
_DIGEST_LENGTH = 64
_HEX_DIGITS = frozenset("0123456789abcdef")
_CONTRACT_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")


def turn_action_install_request_id(action_id: str) -> str:
    """Stable contract-valid ``schedules.install`` request id tied to one durable turn-action record (C51)."""

    candidate = f"sched_install_{action_id}"
    if _CONTRACT_RECORD_ID_RE.fullmatch(candidate):
        return candidate
    digest = hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:24]
    return f"sched_install_{digest}"


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScheduleUpdateV1(_Request):
    """``update_scheduled_job`` inputs, with timestamps already in UTC.

    Empty strings and negative numbers leave a value unchanged, as in the tool.
    """

    schedule_name: str = ""
    clear_schedule_name: bool = False
    instruction: str = ""
    interval_seconds: int = -1
    cron_expression: str = ""
    # IANA time zone the cron expression is read in; empty keeps the current one
    # (a new cron schedule gets its owner's).
    cron_timezone: str = ""
    next_fire_at: str = ""
    repeat_count: int = -1
    enabled: Optional[bool] = None
    paused_until: str = ""
    clear_pause: bool = False
    expires_at_utc: str = ""
    clear_expiration: bool = False
    schedule_kind: str = ""
    schedule_memory_json: str = ""
    clear_schedule_memory: bool = False
    notify: str = ""
    evidence_required: str = ""
    notify_on_failure: Optional[bool] = None

    @model_validator(mode="after")
    def _one_choice_per_field(self) -> "ScheduleUpdateV1":
        pairs = (
            (self.interval_seconds > 0, bool(self.cron_expression.strip()), "interval_seconds or cron_expression"),
            (bool(self.expires_at_utc), self.clear_expiration, "expires_at_utc or clear_expiration"),
            (bool(self.paused_until), self.clear_pause, "paused_until_iso or clear_pause"),
            (bool(self.schedule_memory_json.strip()), self.clear_schedule_memory, "schedule_memory_json or clear_schedule_memory"),
        )
        for first, second, names in pairs:
            if first and second:
                raise ValueError(f"Provide only one of {names}.")
        if self.cron_timezone and self.interval_seconds > 0:
            raise ValueError("cron_timezone applies to cron schedules, not interval ones.")
        if self.cron_timezone:
            try:
                ZoneInfo(self.cron_timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(
                    f"cron_timezone must be an IANA time zone such as America/Chicago, not {self.cron_timezone!r}."
                ) from exc
        return self


class ScheduleChangeRequestV1(_Request):
    """One schedule tool call: which schedule, the version the model read, what to do, and its exact inputs."""

    kind: Literal["schedule"] = "schedule"
    schedule_id: str = Field(min_length=1, max_length=240)
    # The schedule's record_digest when the model read it (module docstring).
    expected_record_digest: str
    action: ScheduleAction
    update: Optional[ScheduleUpdateV1] = None
    paused_until_utc: Optional[str] = None

    @field_validator("expected_record_digest")
    @classmethod
    def _a_listed_version(cls, value: str) -> str:
        if len(value) != _DIGEST_LENGTH or not set(value) <= _HEX_DIGITS:
            raise ValueError(
                "expected_record_digest must be the schedule's record_digest from list_scheduled_jobs "
                "or from your last change to it."
            )
        return value

    @model_validator(mode="after")
    def _inputs_match_action(self) -> "ScheduleChangeRequestV1":
        if (self.action == "update") != (self.update is not None):
            raise ValueError("Only an update carries update fields.")
        if (self.action == "pause") != bool(self.paused_until_utc):
            raise ValueError("A pause needs paused_until_utc, and only a pause has one.")
        return self


class WorkerConfigurationRequestV1(_Request):
    """``configure_scheduled_worker`` inputs; None keeps the saved policy or requirements."""

    kind: Literal["worker_configuration"] = "worker_configuration"
    schedule_id: str = Field(min_length=1, max_length=240)
    action: ConfigureWorkerAction = CONFIGURE_WORKER_ACTION
    target_agent_type: str = Field(min_length=1, max_length=240)
    expected_revision: int = Field(ge=0)
    policy: Optional[ScheduleWorkerPolicySpecV1] = None
    capabilities: Optional[ScheduleCapabilityRequirementsV1] = None
    activate_schedule: bool = False
    convert_exact_target: bool = False


ScheduleRequest = ScheduleChangeRequestV1 | WorkerConfigurationRequestV1


def request_binding(request: ScheduleRequest) -> dict[str, Any]:
    """The request as the stable identity of an approved change (schedule_mutation_digest)."""

    return request.model_dump(mode="json")


@dataclass
class PreparedScheduleChange:
    """A change built against the schedule as it is now; ``commit`` performs it.

    ``commit`` takes the store permit (None for a person's own schedule) and
    returns the result shown to the agent.
    """

    action: str
    schedule: ScheduledMessage
    candidate: Optional[ScheduledMessage]
    owner_id: str
    binding: dict[str, Any]
    changes: dict[str, Any]
    commit: Callable[[Optional[ScheduleMutationPermit]], dict[str, Any]]

    @property
    def operation(self) -> ScheduleMutationOperation:
        return _OPERATIONS[self.action]

    @property
    def system_managed(self) -> bool:
        return is_system_managed_schedule(self.schedule)

    @property
    def before_state_digest(self) -> str:
        return schedule_control_state_digest(self.schedule)

    @property
    def mutation_digest(self) -> str:
        return schedule_mutation_digest(
            schedule=self.schedule,
            operation=self.operation,
            candidate=self.candidate,
            request_binding=self.binding,
        )

    @property
    def reviewed_state_digest(self) -> str:
        return schedule_reviewed_state_digest(self.schedule)

    @property
    def reviewed_change_digest(self) -> str:
        return schedule_reviewed_change_digest(
            schedule=self.schedule,
            operation=self.operation,
            candidate=self.candidate,
            request_binding=self.binding,
        )


__all__ = [
    "CONFIGURE_WORKER_ACTION",
    "ConfigureWorkerAction",
    "PreparedScheduleChange",
    "RECORD_DIGEST_KEY",
    "REPORT_KEY",
    "RESULT_FLAGS",
    "SCHEDULE_NOT_FOUND",
    "ScheduleAction",
    "ScheduleChangeRequestV1",
    "ScheduleRequest",
    "ScheduleUpdateV1",
    "WorkerConfigurationRequestV1",
    "request_binding",
    "turn_action_install_request_id",
]
