"""objectives contracts, independent of runtime hosts and SDKs."""

from custom_messages.contracts.common_v1 import (
    CALENDAR_DATE_PATTERN,
    RECORD_ID_MAX_LENGTH,
    require_calendar_date,
    require_record_id,
    validate_calendar_date,
    validate_finite_number,
    validate_record_id,
)
from custom_messages.enums import ObjectiveCompletionPolicy
from custom_messages.enums import ObjectiveCriterionStatus
from custom_messages.enums import ObjectiveEventType
from custom_messages.enums import ObjectiveHealthDisposition
from custom_messages.enums import ObjectiveHorizon
from custom_messages.enums import ObjectiveMeasurementDirection
from custom_messages.enums import ObjectiveNeedState
from custom_messages.enums import ObjectivePriority
from custom_messages.enums import ObjectiveProposalState
from custom_messages.enums import ObjectiveStatus
from custom_messages.enums import ObjectiveWorkInstalledProfileStatus
from custom_messages.enums import ObjectiveWorkPolicyStatus
from custom_messages.enums import ObjectiveWorkProfileProposalStatus
from custom_messages.enums import ObjectiveWorkProfileScope
from custom_messages.enums import ObjectiveWorkProfileSource
from custom_messages.enums import ObjectiveWorkSessionStatus
from datetime import datetime
from datetime import timezone
from id_generation import new_id
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator
from typing import Any
from typing import Dict
from typing import List
from typing import Literal
from typing import Optional
from zoneinfo import ZoneInfo
from zoneinfo import ZoneInfoNotFoundError

# ``cadence_timezone`` value: the cadence runs in the time zone of the person who
# owns the Objective (the request time zone of the task that installed it),
# else the instance time zone. Any other value is an IANA time zone.
OWNER_CADENCE_TIMEZONE = "owner"

# Explicit bounds for Objective tracking fields (reused by coordinator, wire
# encoding, and gateway hydration so stored records and displays stay bounded).
MAX_OBJECTIVE_NEEDS = 25
MAX_OBJECTIVE_NEED_WHAT_CHARS = 300
MAX_OBJECTIVE_MEASUREMENTS = 12
MAX_OBJECTIVE_MEASUREMENT_NAME_CHARS = 120
MAX_OBJECTIVE_MEASUREMENT_UNIT_CHARS = 40
MAX_OBJECTIVE_MEASUREMENT_POINTS = 60
MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS = 100
MAX_OBJECTIVE_PROPOSALS = 12
MIN_OBJECTIVE_PROPOSAL_OPTIONS = 2
MAX_OBJECTIVE_PROPOSAL_OPTIONS = 4
MAX_OBJECTIVE_PROPOSAL_QUESTION_CHARS = 500
MAX_OBJECTIVE_PROPOSAL_OPTION_LABEL_CHARS = 120
MAX_OBJECTIVE_PROPOSAL_OPTION_COST_CHARS = 300
MAX_OBJECTIVE_PROPOSAL_OPTION_CONSEQUENCE_CHARS = 400
MAX_OBJECTIVE_PROPOSAL_ANSWER_SUMMARY_CHARS = 400


def _strip_required_text(value: Any, *, field_name: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    text = value.strip()
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    if len(text) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters")
    return text


def _strip_optional_text(value: Any, *, field_name: str, max_length: int) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    text = value.strip()
    if not text:
        return None
    if len(text) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters")
    return text


def _strip_bounded_text(value: Any, *, field_name: str, max_length: int) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    text = value.strip()
    if len(text) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters")
    return text


def _cadence_timezone(value: str) -> str:
    text = str(value or "").strip()
    if text.lower() == OWNER_CADENCE_TIMEZONE:
        return OWNER_CADENCE_TIMEZONE
    try:
        return ZoneInfo(text).key
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(
            f"cadence_timezone must be 'owner' or an IANA time zone such as America/Chicago, not {text!r}"
        ) from exc


class ObjectiveSuccessCriterion(BaseModel):
    """One measurable criterion used to decide whether an Objective is satisfied."""

    criterion_id: str = Field(
        default_factory=lambda: new_id("obj_criterion"),
        description="Stable identifier for this objective success criterion.",
    )
    message_class: Literal["ObjectiveSuccessCriterion"] = Field(
        default="ObjectiveSuccessCriterion",
        description="Objective Success Criterion",
    )
    description: str = Field(description="Concrete condition that should become true.")
    status: ObjectiveCriterionStatus = Field(
        default=ObjectiveCriterionStatus.OPEN,
        description="Current criterion lifecycle status.",
    )
    evidence_summary: Optional[str] = Field(
        default=None,
        description="Short evidence summary explaining why the current status is valid.",
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when the criterion was last updated.",
    )


class ObjectiveEventRecord(BaseModel):
    """Append-style event describing Objective lifecycle and linkage changes."""

    event_id: str = Field(
        default_factory=lambda: new_id("objective_event"),
        description="Stable identifier for this objective event.",
    )
    message_class: Literal["ObjectiveEventRecord"] = Field(
        default="ObjectiveEventRecord",
        description="Objective Event Record",
    )
    event_type: ObjectiveEventType = Field(
        description="Structured objective event type."
    )
    summary: str = Field(description="Concise description of the event.")
    task_id: Optional[str] = Field(
        default=None, description="Related manager-local task id, when applicable."
    )
    plan_id: Optional[str] = Field(
        default=None, description="Related manager-local plan id, when applicable."
    )
    schedule_id: Optional[str] = Field(
        default=None, description="Related schedule id, when applicable."
    )
    heartbeat_item_id: Optional[str] = Field(
        default=None, description="Related heartbeat item id, when applicable."
    )
    user_visible: bool = Field(
        default=False,
        description="Whether this event is suitable for user-facing status.",
    )
    details: Dict[str, Any] = Field(
        default_factory=dict, description="Additional structured event details."
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when the event was recorded.",
    )


class ObjectiveScheduleLink(BaseModel):
    """Link from an Objective to a manager-owned scheduled job."""

    schedule_id: str = Field(description="Linked ScheduledMessage id.")
    managed_by_objective: bool = Field(
        default=True,
        description="Whether Objective lifecycle changes should affect this schedule.",
    )
    disabled_by_objective_pause: bool = Field(
        default=False,
        description="Whether the schedule was disabled by an Objective pause/terminal transition.",
    )
    linked_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when the schedule was linked.",
    )


class ObjectiveHeartbeatLink(BaseModel):
    """Link from an Objective to a canonical heartbeat item."""

    heartbeat_item_id: str = Field(description="Linked heartbeat item id.")
    managed_by_objective: bool = Field(
        default=True,
        description="Whether Objective lifecycle changes should affect this heartbeat item.",
    )
    disabled_by_objective_pause: bool = Field(
        default=False,
        description="Whether the heartbeat item was disabled by an Objective pause/terminal transition.",
    )
    linked_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when the heartbeat item was linked.",
    )


class ObjectiveNeedRecord(BaseModel):
    """A dependency on another Objective owned by the same person."""

    need_id: str = Field(
        default_factory=lambda: new_id("obj_need"),
        min_length=1,
        max_length=RECORD_ID_MAX_LENGTH,
        description="Stable identifier for this objective dependency.",
    )
    message_class: Literal["ObjectiveNeedRecord"] = Field(
        default="ObjectiveNeedRecord",
        description="Objective Need Record",
    )
    from_objective_id: str = Field(
        min_length=1,
        max_length=RECORD_ID_MAX_LENGTH,
        description="Objective id that provides what this objective needs.",
    )
    what: str = Field(
        min_length=1,
        max_length=MAX_OBJECTIVE_NEED_WHAT_CHARS,
        description="Concrete deliverable or condition needed from the other objective.",
    )
    needed_by: Optional[str] = Field(
        default=None,
        description="Optional ISO calendar date (YYYY-MM-DD) by which the need is required.",
    )
    state: ObjectiveNeedState = Field(
        default=ObjectiveNeedState.OPEN,
        description="Whether this dependency is currently open or met.",
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when this dependency was last updated.",
    )

    @field_validator("need_id", mode="before")
    @classmethod
    def _validate_need_id(cls, value: Any) -> str:
        return require_record_id(value, field_name="need_id")

    @field_validator("from_objective_id", mode="before")
    @classmethod
    def _validate_from_objective_id(cls, value: Any) -> str:
        return require_record_id(value, field_name="from_objective_id")

    @field_validator("what", mode="before")
    @classmethod
    def _validate_what(cls, value: Any) -> str:
        return _strip_required_text(
            value, field_name="what", max_length=MAX_OBJECTIVE_NEED_WHAT_CHARS
        )

    @field_validator("needed_by", mode="before")
    @classmethod
    def _validate_needed_by(cls, value: Any) -> Optional[str]:
        return validate_calendar_date(value, field_name="needed_by")


class ObjectiveMeasurementPoint(BaseModel):
    """One dated numeric observation inside an Objective measurement series."""

    date: str = Field(
        description="ISO calendar date (YYYY-MM-DD) when the value was recorded.",
    )
    value: float = Field(
        description="Finite numeric value recorded for this date.",
    )
    note: Optional[str] = Field(
        default=None,
        max_length=MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS,
        description="Optional brief note explaining the measurement point.",
    )

    @field_validator("date", mode="before")
    @classmethod
    def _validate_date(cls, value: Any) -> str:
        return require_calendar_date(value, field_name="date")

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, value: Any) -> float:
        validated = validate_finite_number(value, field_name="value", allow_none=False)
        assert validated is not None
        return validated

    @field_validator("note", mode="before")
    @classmethod
    def _validate_note(cls, value: Any) -> Optional[str]:
        return _strip_optional_text(
            value, field_name="note", max_length=MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS
        )


class ObjectiveMeasurementRecord(BaseModel):
    """A bounded time-series metric tracked on an Objective."""

    measurement_id: str = Field(
        default_factory=lambda: new_id("obj_meas"),
        min_length=1,
        max_length=RECORD_ID_MAX_LENGTH,
        description="Stable identifier for this measurement series.",
    )
    message_class: Literal["ObjectiveMeasurementRecord"] = Field(
        default="ObjectiveMeasurementRecord",
        description="Objective Measurement Record",
    )
    name: str = Field(
        min_length=1,
        max_length=MAX_OBJECTIVE_MEASUREMENT_NAME_CHARS,
        description="Human-readable measurement name.",
    )
    unit: str = Field(
        default="",
        max_length=MAX_OBJECTIVE_MEASUREMENT_UNIT_CHARS,
        description="Optional measurement unit (for example ms, %, USD).",
    )
    target: Optional[float] = Field(
        default=None,
        description="Optional finite numeric target for this measurement.",
    )
    better_direction: ObjectiveMeasurementDirection = Field(
        default=ObjectiveMeasurementDirection.HIGHER,
        description="Whether higher or lower values represent improvement.",
    )
    points: List[ObjectiveMeasurementPoint] = Field(
        default_factory=list,
        max_length=MAX_OBJECTIVE_MEASUREMENT_POINTS,
        description="Dated numeric points with unique dates sorted ascending.",
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when this measurement was last updated.",
    )

    @field_validator("measurement_id", mode="before")
    @classmethod
    def _validate_measurement_id(cls, value: Any) -> str:
        record_id = require_record_id(value, field_name="measurement_id")
        _, sep, suffix = record_id.rpartition(":")
        if sep and CALENDAR_DATE_PATTERN.match(suffix):
            raise ValueError(
                "measurement_id must not end with ':<YYYY-MM-DD>' because that suffix is reserved for measurement point keys."
            )
        return record_id

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: Any) -> str:
        return _strip_required_text(
            value, field_name="name", max_length=MAX_OBJECTIVE_MEASUREMENT_NAME_CHARS
        )

    @field_validator("unit", mode="before")
    @classmethod
    def _validate_unit(cls, value: Any) -> str:
        return _strip_bounded_text(
            value, field_name="unit", max_length=MAX_OBJECTIVE_MEASUREMENT_UNIT_CHARS
        )

    @field_validator("target", mode="before")
    @classmethod
    def _validate_target(cls, value: Any) -> Optional[float]:
        return validate_finite_number(value, field_name="target", allow_none=True)

    @model_validator(mode="after")
    def _normalize_points(self) -> "ObjectiveMeasurementRecord":
        seen_dates: set[str] = set()
        for point in self.points:
            if point.date in seen_dates:
                raise ValueError(
                    f"Measurement {self.measurement_id!r} contains duplicate point date {point.date!r}"
                )
            seen_dates.add(point.date)
        self.points = sorted(self.points, key=lambda point: point.date)
        return self


class ObjectiveProposalOption(BaseModel):
    """One concrete option inside an Objective choice put to the person."""

    option_id: str = Field(
        default_factory=lambda: new_id("obj_opt"),
        min_length=1,
        max_length=RECORD_ID_MAX_LENGTH,
        description="Stable identifier for this option within its proposal.",
    )
    label: str = Field(
        min_length=1,
        max_length=MAX_OBJECTIVE_PROPOSAL_OPTION_LABEL_CHARS,
        description="Short label naming this option.",
    )
    cost: str = Field(
        default="",
        max_length=MAX_OBJECTIVE_PROPOSAL_OPTION_COST_CHARS,
        description="Expected effort, time, or cost of choosing this option.",
    )
    consequence: str = Field(
        default="",
        max_length=MAX_OBJECTIVE_PROPOSAL_OPTION_CONSEQUENCE_CHARS,
        description="Expected outcome or trade-off of choosing this option.",
    )

    @field_validator("option_id", mode="before")
    @classmethod
    def _validate_option_id(cls, value: Any) -> str:
        return require_record_id(value, field_name="option_id")

    @field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: Any) -> str:
        return _strip_required_text(
            value, field_name="label", max_length=MAX_OBJECTIVE_PROPOSAL_OPTION_LABEL_CHARS
        )

    @field_validator("cost", mode="before")
    @classmethod
    def _validate_cost(cls, value: Any) -> str:
        return _strip_bounded_text(
            value, field_name="cost", max_length=MAX_OBJECTIVE_PROPOSAL_OPTION_COST_CHARS
        )

    @field_validator("consequence", mode="before")
    @classmethod
    def _validate_consequence(cls, value: Any) -> str:
        return _strip_bounded_text(
            value,
            field_name="consequence",
            max_length=MAX_OBJECTIVE_PROPOSAL_OPTION_CONSEQUENCE_CHARS,
        )


class ObjectiveProposalRecord(BaseModel):
    """A conversational choice put to the person (answered in chat, never an access decision)."""

    proposal_id: str = Field(
        default_factory=lambda: new_id("obj_prop"),
        min_length=1,
        max_length=RECORD_ID_MAX_LENGTH,
        description="Stable identifier for this proposal.",
    )
    message_class: Literal["ObjectiveProposalRecord"] = Field(
        default="ObjectiveProposalRecord",
        description="Objective Proposal Record",
    )
    question: str = Field(
        min_length=1,
        max_length=MAX_OBJECTIVE_PROPOSAL_QUESTION_CHARS,
        description="Clear question naming the decision put to the person.",
    )
    options: List[ObjectiveProposalOption] = Field(
        min_length=MIN_OBJECTIVE_PROPOSAL_OPTIONS,
        max_length=MAX_OBJECTIVE_PROPOSAL_OPTIONS,
        description="Two to four structured options.",
    )
    recommended_option_id: Optional[str] = Field(
        default=None,
        description="Optional option_id recommended by the team lead.",
    )
    state: ObjectiveProposalState = Field(
        default=ObjectiveProposalState.OPEN,
        description="Whether this proposal is open, answered, or withdrawn.",
    )
    chosen_option_id: Optional[str] = Field(
        default=None,
        description="Optional option_id chosen by the person when answered.",
    )
    answer_summary: Optional[str] = Field(
        default=None,
        max_length=MAX_OBJECTIVE_PROPOSAL_ANSWER_SUMMARY_CHARS,
        description="Optional summary of the person's chat answer or why the proposal was withdrawn.",
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when this proposal was created.",
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when this proposal was last updated.",
    )

    @field_validator("proposal_id", mode="before")
    @classmethod
    def _validate_proposal_id(cls, value: Any) -> str:
        return require_record_id(value, field_name="proposal_id")

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        return _strip_required_text(
            value, field_name="question", max_length=MAX_OBJECTIVE_PROPOSAL_QUESTION_CHARS
        )

    @field_validator("recommended_option_id", "chosen_option_id", mode="before")
    @classmethod
    def _validate_option_ref(cls, value: Any) -> Optional[str]:
        return validate_record_id(value, field_name="option_id")

    @field_validator("answer_summary", mode="before")
    @classmethod
    def _validate_answer_summary(cls, value: Any) -> Optional[str]:
        return _strip_optional_text(
            value,
            field_name="answer_summary",
            max_length=MAX_OBJECTIVE_PROPOSAL_ANSWER_SUMMARY_CHARS,
        )

    @model_validator(mode="after")
    def _validate_options_and_refs(self) -> "ObjectiveProposalRecord":
        option_ids = [opt.option_id for opt in self.options]
        if len(set(option_ids)) != len(option_ids):
            raise ValueError(
                f"Proposal {self.proposal_id!r} contains duplicate option_id values"
            )
        option_id_set = set(option_ids)
        if self.recommended_option_id is not None and self.recommended_option_id not in option_id_set:
            raise ValueError(
                f"recommended_option_id {self.recommended_option_id!r} does not match any option in proposal {self.proposal_id!r}"
            )
        if self.chosen_option_id is not None and self.chosen_option_id not in option_id_set:
            raise ValueError(
                f"chosen_option_id {self.chosen_option_id!r} does not match any option in proposal {self.proposal_id!r}"
            )
        if self.state is ObjectiveProposalState.ANSWERED:
            if self.chosen_option_id is None and self.answer_summary is None:
                raise ValueError(
                    f"Answered proposal {self.proposal_id!r} must set chosen_option_id or answer_summary"
                )
        elif self.chosen_option_id is not None:
            raise ValueError(
                f"Proposal {self.proposal_id!r} in state {self.state.value!r} cannot set chosen_option_id"
            )
        return self


class ObjectiveRecord(BaseModel):
    """Manager-owned durable desired outcome or standing responsibility."""

    objective_id: str = Field(
        default_factory=lambda: new_id("objective_id"),
        description="Stable manager-local identifier for this durable objective.",
    )
    message_class: Literal["Objective"] = Field(
        default="Objective", description="Objective"
    )
    title: str = Field(description="Short user-visible objective title.")
    desired_outcome: str = Field(
        description="Durable description of the outcome being pursued or maintained."
    )
    why: str = Field(
        description="Rationale for pursuing or maintaining this objective."
    )
    status: ObjectiveStatus = Field(
        default=ObjectiveStatus.ACTIVE,
        description="Current objective lifecycle status.",
    )
    horizon: ObjectiveHorizon = Field(description="Objective time horizon.")
    priority: ObjectivePriority = Field(
        default=ObjectivePriority.NORMAL, description="Objective priority."
    )
    completion_policy: ObjectiveCompletionPolicy = Field(
        default=ObjectiveCompletionPolicy.MANAGER_DECIDES,
        description="Policy used to decide whether the objective is satisfied.",
    )
    success_criteria: List[ObjectiveSuccessCriterion] = Field(
        default_factory=list,
        description="Criteria used to decide whether the objective is satisfied.",
    )
    constraints: List[str] = Field(
        default_factory=list, description="Durable constraints that shape execution."
    )
    non_goals: List[str] = Field(
        default_factory=list, description="Explicitly excluded outcomes."
    )
    target_date: Optional[str] = Field(
        default=None,
        description="Optional ISO calendar date (YYYY-MM-DD) when the objective is expected to finish.",
    )
    needs: List[ObjectiveNeedRecord] = Field(
        default_factory=list,
        max_length=MAX_OBJECTIVE_NEEDS,
        description="Other Objectives of the same owner that this Objective depends on.",
    )
    measurements: List[ObjectiveMeasurementRecord] = Field(
        default_factory=list,
        max_length=MAX_OBJECTIVE_MEASUREMENTS,
        description="Bounded numeric measurement series tracked on this Objective.",
    )
    proposals: List[ObjectiveProposalRecord] = Field(
        default_factory=list,
        max_length=MAX_OBJECTIVE_PROPOSALS,
        description="Conversational choices put to the person (never access decisions).",
    )
    progress_summary: Optional[str] = Field(
        default=None, description="Current compact progress summary."
    )
    current_focus: Optional[str] = Field(
        default=None, description="Current execution or monitoring focus."
    )
    owner_agent_id: Optional[str] = Field(
        default=None, description="Agent id that owns this objective."
    )
    owner_agent_name: Optional[str] = Field(
        default=None, description="Human-readable owner agent name."
    )
    owner_canonical_user_id: Optional[str] = Field(
        default=None,
        description="Authenticated user that owns this objective.",
    )
    team_id: Optional[str] = Field(
        default=None, description="Team associated with the objective."
    )
    owner_named_agent_type: Optional[str] = Field(
        default=None, description="Named agent type that owns this objective."
    )
    root_conversation_id: Optional[str] = Field(
        default=None, description="Primary durable conversation id, when any."
    )
    created_by_task_id: Optional[str] = Field(
        default=None, description="Task id that created this objective."
    )
    promoted_from_task_id: Optional[str] = Field(
        default=None, description="Task id from which this objective was promoted."
    )
    current_plan_id: Optional[str] = Field(
        default=None, description="Current plan attempt for this objective."
    )
    plan_ids: List[str] = Field(
        default_factory=list, description="Plan ids associated with this objective."
    )
    related_task_ids: List[str] = Field(
        default_factory=list, description="Task ids associated with this objective."
    )
    recovery_task_ids: List[str] = Field(
        default_factory=list,
        description="Recovery task ids associated with this objective.",
    )
    schedule_links: List[ObjectiveScheduleLink] = Field(
        default_factory=list,
        description="Schedules associated with this objective.",
    )
    heartbeat_links: List[ObjectiveHeartbeatLink] = Field(
        default_factory=list,
        description="Heartbeat items associated with this objective.",
    )
    event_log: List[ObjectiveEventRecord] = Field(
        default_factory=list,
        description="Recent append-style objective lifecycle and linkage events.",
    )
    requires_user_confirmation: bool = Field(
        default=False,
        description="Whether user confirmation is required before marking satisfied.",
    )
    user_confirmation_summary: Optional[str] = Field(
        default=None, description="Summary of user confirmation."
    )
    satisfied_by_task_id: Optional[str] = Field(
        default=None, description="Task id whose result satisfied the objective."
    )
    satisfied_at: Optional[str] = Field(
        default=None, description="Timestamp when the objective was satisfied."
    )
    deletion_operation_id: Optional[str] = Field(
        default=None,
        description="Idempotency key for a recoverable Objective deletion.",
    )
    deletion_requested_at: Optional[str] = Field(
        default=None,
        description="Timestamp when the owner requested recoverable deletion.",
    )
    deleted_at: Optional[str] = Field(
        default=None,
        description="Timestamp when the recoverable Objective tombstone completed.",
    )
    deletion_summary: Optional[str] = Field(
        default=None,
        description="Last durable result of the Objective deletion state machine.",
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when the objective was first created.",
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp when the objective was last updated.",
    )

    @field_validator("target_date", mode="before")
    @classmethod
    def _validate_target_date(cls, value: Any) -> Optional[str]:
        return validate_calendar_date(value, field_name="target_date")

    @model_validator(mode="after")
    def _validate_tracking_collections(self) -> "ObjectiveRecord":
        if len({need.need_id for need in self.needs}) != len(self.needs):
            raise ValueError("Objective needs must have unique need_id values")
        if len({m.measurement_id for m in self.measurements}) != len(self.measurements):
            raise ValueError("Objective measurements must have unique measurement_id values")
        if len({p.proposal_id for p in self.proposals}) != len(self.proposals):
            raise ValueError("Objective proposals must have unique proposal_id values")
        return self


# What an Objective's version covers: the fields an agent decides on and edits
# (``objective_version``). An agent's change names the version it read, and the
# store refuses it with ``changed_since_read`` when these fields changed since
# (``storage.objective_repository.ObjectiveRepository.change_objective``).
# ``target_date`` and ``needs`` live here because they are structural
# commitments and cross-objective dependencies (like ``horizon``, ``priority``,
# ``constraints``, and ``success_criteria``), so concurrent edits must pass a
# fresh ``expected_version``.
OBJECTIVE_VERSION_FIELDS = frozenset(
    {
        "objective_id",
        "title",
        "desired_outcome",
        "why",
        "horizon",
        "priority",
        "completion_policy",
        "success_criteria",
        "constraints",
        "non_goals",
        "requires_user_confirmation",
        "target_date",
        "needs",
    }
)
# What the version leaves out: what the runtime records as work happens, and
# who holds the record. Linked tasks, plans, recovery tasks, schedules and
# heartbeat items, the event log, progress and current focus, ``measurements``
# and ``proposals`` (which evolve incrementally as scheduled runs report data
# points or as chat answers arrive, and merge by entry id/date in the store
# while still being tracked per entry in ``storage.objective_changes``), the
# status with what is recorded with it (satisfaction, confirmation, deletion),
# owners and timestamps. These change whenever a linked task arrives or ends,
# so a version that covered them would refuse every agent edit made while work
# runs. Changes to them merge into the stored record instead (trusted
# bookkeeping). Every field is in exactly one of the two sets
# (tests/test_objective_versions.py).
OBJECTIVE_BOOKKEEPING_FIELDS = frozenset(
    {
        "message_class",
        "status",
        "progress_summary",
        "current_focus",
        "measurements",
        "proposals",
        "owner_agent_id",
        "owner_agent_name",
        "owner_canonical_user_id",
        "team_id",
        "owner_named_agent_type",
        "root_conversation_id",
        "created_by_task_id",
        "promoted_from_task_id",
        "current_plan_id",
        "plan_ids",
        "related_task_ids",
        "recovery_task_ids",
        "schedule_links",
        "heartbeat_links",
        "event_log",
        "user_confirmation_summary",
        "satisfied_by_task_id",
        "satisfied_at",
        "deletion_operation_id",
        "deletion_requested_at",
        "deleted_at",
        "deletion_summary",
        "created_at",
        "updated_at",
    }
)


def objective_version(objective: ObjectiveRecord) -> str:
    """The version an agent reads with an Objective and names when it changes it.

    A digest of ``OBJECTIVE_VERSION_FIELDS`` (success criteria and needs without
    their ``updated_at`` timestamps), never a timestamp or a counter: it changes
    exactly when what an agent decided on changes, it needs no stored column,
    and it stays the same across restarts, custody changes and the team
    transfer.

    ``target_date`` (when ``None``) and ``needs`` (when empty) are omitted from
    the hashed document so existing Objectives keep their exact pre-upgrade
    version digest across upgrades (C09).
    """

    from custom_messages.contracts.common_v1 import contract_sha256

    document = objective.model_dump(mode="json", include=set(OBJECTIVE_VERSION_FIELDS))
    document["success_criteria"] = [
        {key: value for key, value in criterion.items() if key != "updated_at"}
        for criterion in document["success_criteria"]
    ]
    if document.get("target_date") is None:
        document.pop("target_date", None)
    raw_needs = document.get("needs") or []
    if not raw_needs:
        document.pop("needs", None)
    else:
        document["needs"] = [
            {key: value for key, value in need.items() if key != "updated_at"}
            for need in raw_needs
        ]
    return contract_sha256(document)


class ObjectiveWorkBudget(BaseModel):
    """Immutable budget snapshot for one objective work session."""

    message_class: Literal["ObjectiveWorkBudget"] = "ObjectiveWorkBudget"
    model_config = ConfigDict(extra="forbid")
    active_seconds: int = Field(gt=0)
    checkpoint_reserve_seconds: int = Field(ge=0)
    checkpoint_reserve_turns: int = Field(default=0, ge=0)
    checkpoint_reserve_tokens: int = Field(default=0, ge=0)
    checkpoint_reserve_tool_calls: int = Field(default=0, ge=0)
    turns: int = Field(gt=0)
    total_tokens: int = Field(gt=0)
    tool_calls: int = Field(gt=0)


class ObjectiveWorkProfile(BaseModel):
    """Reusable cadence and budget contract for bounded Objective execution."""

    message_class: Literal["ObjectiveWorkProfile"] = "ObjectiveWorkProfile"
    model_config = ConfigDict(extra="forbid")
    cadence_cron: str
    cadence_timezone: str = OWNER_CADENCE_TIMEZONE
    budget: ObjectiveWorkBudget

    @model_validator(mode="after")
    def _normalize_cadence_timezone(self) -> "ObjectiveWorkProfile":
        self.cadence_timezone = _cadence_timezone(self.cadence_timezone)
        return self


class ObjectiveWorkProfileProposal(BaseModel):
    """Immutable, owner-scoped proposal awaiting exact user acceptance."""

    schema_version: Literal[1] = 1
    proposal_id: str = Field(default_factory=lambda: new_id("objwork_prop"))
    message_class: Literal["ObjectiveWorkProfileProposal"] = (
        "ObjectiveWorkProfileProposal"
    )
    owner_agent_id: str
    owner_canonical_user_id: str
    source_task_id: str
    scope: ObjectiveWorkProfileScope
    objective_id: Optional[str] = None
    profile_name: str
    profile: ObjectiveWorkProfile
    rationale: str
    replace_existing: bool = False
    replaces_installed_profile_id: Optional[str] = None
    replaces_installed_profile_digest: Optional[str] = None
    expected_policy_state_digest: Optional[str] = None
    proposal_digest: str
    status: ObjectiveWorkProfileProposalStatus = (
        ObjectiveWorkProfileProposalStatus.PENDING
    )
    created_at: str
    expires_at: str
    applied_at: Optional[str] = None
    applied_by_task_id: Optional[str] = None
    acceptance_summary: Optional[str] = None
    installed_profile_id: Optional[str] = None
    applied_policy_id: Optional[str] = None

    @model_validator(mode="after")
    def _validate_scope_target(self) -> "ObjectiveWorkProfileProposal":
        if self.scope == ObjectiveWorkProfileScope.OBJECTIVE and not self.objective_id:
            raise ValueError("objective-scoped profile proposals require objective_id")
        if self.scope == ObjectiveWorkProfileScope.REUSABLE and self.objective_id:
            raise ValueError("reusable profile proposals must not bind an objective_id")
        replacement_fields = (
            self.replaces_installed_profile_id,
            self.replaces_installed_profile_digest,
        )
        if self.replace_existing and not all(replacement_fields):
            raise ValueError(
                "replacement proposals require the installed profile id and digest"
            )
        if not self.replace_existing and any(replacement_fields):
            raise ValueError(
                "non-replacement proposals cannot bind installed profile state"
            )
        if self.scope == ObjectiveWorkProfileScope.OBJECTIVE and any(
            replacement_fields
        ):
            raise ValueError(
                "objective-scoped proposals cannot bind installed profile state"
            )
        if (
            self.scope == ObjectiveWorkProfileScope.REUSABLE
            and self.expected_policy_state_digest
        ):
            raise ValueError("reusable proposals cannot bind an Objective policy state")
        return self


class ObjectiveWorkInstalledProfile(BaseModel):
    """Owner-scoped reusable profile installed from one accepted proposal."""

    schema_version: Literal[1] = 1
    installed_profile_id: str = Field(default_factory=lambda: new_id("objwork_prof"))
    message_class: Literal["ObjectiveWorkInstalledProfile"] = (
        "ObjectiveWorkInstalledProfile"
    )
    owner_agent_id: str
    owner_canonical_user_id: str
    profile_name: str
    profile: ObjectiveWorkProfile
    source_proposal_id: str
    proposal_digest: str
    installed_by_task_id: str
    acceptance_summary: str
    status: ObjectiveWorkInstalledProfileStatus = (
        ObjectiveWorkInstalledProfileStatus.ACTIVE
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    removed_at: Optional[str] = None
    removed_by_task_id: Optional[str] = None
    removal_summary: Optional[str] = None

    @model_validator(mode="after")
    def _validate_removal_provenance(self) -> "ObjectiveWorkInstalledProfile":
        removal_fields = (
            self.removed_at,
            self.removed_by_task_id,
            self.removal_summary,
        )
        if self.status == ObjectiveWorkInstalledProfileStatus.REMOVED and not all(
            removal_fields
        ):
            raise ValueError("removed profiles require complete removal provenance")
        if self.status == ObjectiveWorkInstalledProfileStatus.ACTIVE and any(
            removal_fields
        ):
            raise ValueError("active profiles cannot contain removal provenance")
        return self


class ObjectiveWorkPolicy(BaseModel):
    """Explicitly accepted, durable policy for time-boxing one objective."""

    policy_id: str = Field(default_factory=lambda: new_id("objwork_policy"))
    message_class: Literal["ObjectiveWorkPolicy"] = "ObjectiveWorkPolicy"
    objective_id: str
    owner_agent_id: str
    profile_name: str
    profile_source: ObjectiveWorkProfileSource = ObjectiveWorkProfileSource.CONFIGURED
    profile_digest: Optional[str] = None
    owner_canonical_user_id: Optional[str] = None
    installed_profile_id: Optional[str] = None
    profile_proposal_id: Optional[str] = None
    status: ObjectiveWorkPolicyStatus = ObjectiveWorkPolicyStatus.ACTIVE
    disabled_by_objective_control: bool = False
    cadence_cron: str
    cadence_timezone: str = OWNER_CADENCE_TIMEZONE
    required_skills: List[str] = Field(default_factory=list)
    budget: ObjectiveWorkBudget
    accepted_by_task_id: str
    acceptance_summary: str
    schedule_id: Optional[str] = None
    next_run_at: Optional[str] = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @model_validator(mode="after")
    def _normalize_cadence_timezone(self) -> "ObjectiveWorkPolicy":
        self.cadence_timezone = _cadence_timezone(self.cadence_timezone)
        return self


class ObjectiveWorkSession(BaseModel):
    """Durable execution window whose limits are checked only at safe boundaries."""

    session_id: str = Field(default_factory=lambda: new_id("objwork_session"))
    message_class: Literal["ObjectiveWorkSession"] = "ObjectiveWorkSession"
    policy_id: str
    objective_id: str
    owner_agent_id: str
    task_id: str
    status: ObjectiveWorkSessionStatus = ObjectiveWorkSessionStatus.SCHEDULED
    budget: ObjectiveWorkBudget
    required_skills: List[str] = Field(default_factory=list)
    activated_skills: List[str] = Field(default_factory=list)
    started_at: Optional[str] = None
    safe_deadline_at: Optional[str] = None
    hard_deadline_at: Optional[str] = None
    ended_at: Optional[str] = None
    active_seconds_used: float = Field(default=0.0, ge=0)
    turns_used: int = Field(default=0, ge=0)
    input_tokens_used: int = Field(default=0, ge=0)
    output_tokens_used: int = Field(default=0, ge=0)
    total_tokens_used: int = Field(default=0, ge=0)
    cache_read_input_tokens_used: int = Field(default=0, ge=0)
    cache_write_input_tokens_used: int = Field(default=0, ge=0)
    tool_calls_used: int = Field(default=0, ge=0)
    yield_reason: Optional[str] = None
    checkpoint_id: Optional[str] = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ObjectiveWorkCheckpoint(BaseModel):
    """OODA-shaped continuation record written before a bounded session yields."""

    checkpoint_id: str = Field(default_factory=lambda: new_id("objwork_ckpt"))
    message_class: Literal["ObjectiveWorkCheckpoint"] = "ObjectiveWorkCheckpoint"
    session_id: str
    policy_id: str
    objective_id: str
    owner_agent_id: str
    health: ObjectiveHealthDisposition
    observe: str
    orient: str
    decide: str
    act: str
    evidence_delta: List[str] = Field(default_factory=list)
    completed_subgoals: List[str] = Field(default_factory=list)
    next_subgoal: Optional[str] = None
    blockers: List[str] = Field(default_factory=list)
    in_flight_effects: List[str] = Field(default_factory=list)
    artifacts: List[str] = Field(default_factory=list)
    degraded: bool = False
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
