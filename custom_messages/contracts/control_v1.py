"""control v1 contracts, independent of runtime hosts and SDKs."""

from custom_messages.contracts.access_v2 import PersonStanding
from custom_messages.contracts.status_v1 import StatusFindingV1
from custom_messages.enums import ControlType
from custom_messages.enums import MessageMetaType
from custom_messages.enums import ProgressState
from enum import StrEnum
from id_generation import new_id
from pydantic import BaseModel
from pydantic import Field
from pydantic import PrivateAttr
from typing import Any
from typing import Dict
from typing import List
from typing import Literal
from typing import Optional


class Instruction(BaseModel):
    """
    Definition of a specific instruction.

    Attributes:
        instruction (str): A specific instruction as a string. In a ControlInstruction an agent acts only on
            'stop', for the task it targets; an agent is paused, resumed or stopped only by the team lead's signed
            agent.pause, agent.resume and agent.exit (custom_agents.live_controls).
    """

    instruction_id: str = Field(
        default_factory=lambda: new_id("instruction_id"),
        description="Unique identifier for the instruction.",
    )
    message_class: Literal["Instruction"] = Field(
        default="Instruction", description="Instruction"
    )
    instruction: str = Field(
        description=(
            "A specific instruction as a string. In a ControlInstruction an agent acts only on 'stop', for the task "
            "it targets; an agent is paused, resumed or stopped only by the team lead's signed agent.pause, "
            "agent.resume and agent.exit."
        )
    )

    def get_id(self) -> str:
        return self.instruction_id


class NoOpMessage(BaseModel):
    """
    NOOP Message that does not get acted upon but might carry some general information output by the LLM.
    Could be used for LLM to output acknowledgement of receiving some information.

    Attributes:
        info_message (str): An optional informational message carried by the NOOP message.
    """

    noop_id: str = Field(
        default_factory=lambda: new_id("noop_id"),
        description="Unique identifier for the noop.",
    )
    message_class: Literal["NoOpMessage"] = Field(
        default="NoOpMessage", description="No-Op Message"
    )
    info_message: Optional[str] = Field(
        description="An optional informational message carried by the NOOP message."
    )

    def get_id(self) -> str:
        return self.noop_id


class ControlInstruction(BaseModel):
    """
    A message type for controlling the behavior of agents or teams.

    Attributes:
        type (ControlType): The type of control message being sent, such as a control command or a status request.
        instruction (Instruction): The instruction to execute. Agents act only on 'stop', for the task it targets;
            an agent is paused, resumed or stopped only by the team lead's signed agent.pause, agent.resume and
            agent.exit (custom_agents.live_controls), and any other instruction is dropped and logged.
    """

    instruction_id: str = Field(
        default_factory=lambda: new_id("instruction_id"),
        description="Unique identifier for the instruction.",
    )
    message_class: Literal["ControlInstruction"] = Field(
        default="ControlInstruction", description="Control Instruction"
    )
    type: ControlType
    instruction: Instruction
    target_task_id: Optional[str] = Field(
        default=None,
        description="Optional active task identifier targeted by this control message.",
    )
    target_correlation_id: Optional[str] = Field(
        default=None,
        description="Optional request-local correlation id targeted by this control message.",
    )
    reason: Optional[str] = Field(
        default=None,
        description="Optional operator-visible reason for the control action.",
    )
    cascade_to_subtasks: bool = Field(
        default=True,
        description="Whether the runtime should also stop any outstanding delegated subtasks for the targeted task.",
    )
    runtime_settings: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured runtime settings payload for non-task operational controls.",
    )

    def get_id(self) -> str:
        return self.instruction_id


class AgentCreationRequest(BaseModel):
    """
    Message type for requesting the instantiation of a new AI Agent.
    This message allows for specifying the desired quantity and type of agent to be created.

    Attributes:
        agent_quantity (int):
            The number of agents of this type to create. Defaults to 1.
        named_agent_type (Optional[str]):
            The class of the agent to create (from available agent options).
            If None, a default agent type will be used.
    """

    request_id: str = Field(
        default_factory=lambda: new_id("request_id"),
        description="Unique identifier for the request.",
    )
    message_class: Literal["AgentCreationRequest"] = Field(
        default="AgentCreationRequest", description="Agent Creation Request"
    )
    agent_quantity: int = Field(default=1, ge=1, le=1000, description="Number of agents of this type, bounded again by current team capacity.")
    named_agent_type: str = Field(description="Named Type of agent to instantiate.")
    team_id: Optional[str] = Field(
        default="NO_TEAM",
        description="Id of the team for which the agent should be instantiated.",
    )
    mcp_profile_names: Optional[List[str]] = Field(
        default=None,
        description="Optional list of trusted MCP profile names to attach when this agent instance starts.",
    )
    idle_ttl_seconds: Optional[float] = Field(
        default=None,
        gt=0, le=86400, allow_inf_nan=False,
        description="Optional idle TTL for ephemeral dynamically spawned agents. Startup-supervised agents ignore this.",
    )

    def get_id(self) -> str:
        return self.request_id


class AgentStatus(BaseModel):
    """
    Represents the status of an agent, including assignment details, activity state, and other information.
    This class is also used for requesting AgentStatus, in which case only info_type and status_type are required fields.

    Attributes:
        team_id (Optional[str]): ID of the team this agent belongs to. Defaults to 'NO_TEAM'.
        named_agent_type (Optional[str]): Named type of the agent. Will be used during instantiation requests to look up and set agent's parameters (e.g. role, backstory, tools). Not unique - e.g: CodeWritingAgent
        self_id (Optional[str]): ID of current agent. This is synonymous with the ID of the queue on which this agent is listening.
        is_paused (Optional[bool]): Indicates whether the processing is paused.
        is_executing (Optional[bool]): Indicates whether the agent's execution slot is currently occupied.
        has_execution_capacity (Optional[bool]): Indicates whether the agent can immediately start executing another top-level task.
        is_busy (Optional[bool]): Deprecated alias for is_executing.
        name (Optional[str]): Unique (typically randomly generated) name of the agent to help LLMs remember it.
        tools (Optional[List[str]]): List of tools at this agent's disposal. Defaults to an empty list.
        available_skills (Optional[List[str]]): Semantic names of skills this agent can activate. Defaults to an empty list.
        is_exiting (Optional[bool]): Indicates whether the agent is exiting and this is its last status update. Defaults to False.
        is_team_lead (Optional[bool]): Indicates whether this agent is team leader. Defaults to False.
        top_level_queue_depth (Optional[int]): Runnable queued top-level tasks waiting to execute.
        waiting_top_level_task_count (Optional[int]): Top-level tasks blocked in WAITING.
        deferred_message_count (Optional[int]): Inbound messages deferred while execution capacity was unavailable.
        diagnostic (Optional[dict]): Optional diagnostic information like available memory, queue metrics, number of messages in conversation, uptime, current problem being worked etc. Defaults to None.
        agent_pubkey (Optional[str]): Optional agent's public key for secure communication.
        agent_role (Optional[str]): Agent's self-reported role.
        info_type (ControlType): Specifies the type of status information requested or provided (e.g., basic, full). Defaults to ControlType.STATUS_REQUEST_BASIC.
        status_type (MessageMetaType): Indicates whether this is a request for status or a response to a request with own status.
    """

    message_class: Literal["AgentStatus"] = Field(
        default="AgentStatus", description="Agent Status"
    )
    agent_status_id: str = Field(
        default_factory=lambda: new_id("agent_status_id"),
        description="Unique identifier for the task.",
    )
    team_id: Optional[str] = Field(
        default="NO_TEAM", description="Id of the team this agent belongs to"
    )
    named_agent_type: Optional[str] = Field(
        description="Named type of the agent. Will be used during instantiation requests to look up and set agent's parameters (e.g. role, backstory, tools). Not unique - e.g: CodeWritingAgent"
    )
    self_id: Optional[str] = Field(description="Id of current agent")
    is_paused: Optional[bool] = Field(description="Is the processing paused?")
    is_executing: Optional[bool] = Field(
        default=None,
        description="Whether the agent is actively executing work right now.",
    )
    has_execution_capacity: Optional[bool] = Field(
        default=None,
        description="Whether the agent can immediately start executing another top-level task.",
    )
    is_busy: Optional[bool] = Field(
        default=None, description="Deprecated alias for is_executing."
    )
    name: Optional[str] = Field(
        description="Unique (typically randomly generated) name of the agent to help LLMs rember it"
    )
    tools: Optional[List[str]] = Field(
        default_factory=list, description="Tools at this agent's disposal"
    )
    available_skills: Optional[List[str]] = Field(
        default_factory=list,
        description="Semantic names of skills this agent can activate",
    )
    status_findings: List[StatusFindingV1] = Field(
        default_factory=list,
        description="Problems this agent knows about itself, for administrators' Status page (custom_agents.status_findings).",
    )
    is_exiting: Optional[bool] = Field(
        default=False,
        description="Indicates whether the agent is exiting and this is its last status update",
    )
    accepting_work: bool = Field(
        default=True,
        description="False while a worker winds down after losing its launch lease: it still finishes tasks it holds and stays present, but takes no new work, so delegation must not count it as an available worker.",
    )
    is_team_lead: Optional[bool] = Field(
        default=False, description="Indicates whether this agent is team leader"
    )
    top_level_queue_depth: Optional[int] = Field(
        default=None, description="Runnable queued top-level tasks waiting to execute."
    )
    waiting_top_level_task_count: Optional[int] = Field(
        default=None, description="Top-level tasks currently blocked in WAITING."
    )
    deferred_message_count: Optional[int] = Field(
        default=None, description="Inbound messages currently deferred by the agent."
    )
    current_task_id: Optional[str] = Field(
        default=None, description="Current locally executing task id, when known."
    )
    current_task_age_seconds: Optional[int] = Field(
        default=None, description="Approximate age in seconds of the current task."
    )
    context_window_tokens: Optional[int] = Field(
        default=None,
        description="Configured or inferred context-window token limit used for pressure estimates.",
    )
    estimated_context_tokens: Optional[int] = Field(
        default=None,
        description="Heuristic estimated tokens in current prompt-relevant context.",
    )
    context_fill_ratio: Optional[float] = Field(
        default=None,
        description="estimated_context_tokens divided by context_window_tokens.",
    )
    context_pressure_level: Optional[str] = Field(
        default=None,
        description="Heuristic context pressure level: low, moderate, high, critical, or unknown.",
    )
    tool_call_budget_fill_ratio: Optional[float] = Field(
        default=None,
        description="Observed tool-call count divided by configured per-task tool-call limit.",
    )
    tool_result_budget_fill_ratio: Optional[float] = Field(
        default=None,
        description="Observed tool-result characters divided by configured invocation result-character limit.",
    )
    diagnostic: Optional[dict] = Field(
        default=None,
        description="(optional) diagnostic information like available memory, number of messages in conversation, uptime, current problem being worked etc.",
    )
    agent_pubkey: Optional[str] = Field(
        default=None,
        description="(optional) agent's public key for secure communication",
    )
    agent_role: Optional[str] = Field(description="Agent's self-reported role")
    last_seen_at: Optional[str] = Field(
        default=None,
        description="ISO 8601 UTC timestamp of when the agent sent this status.",
    )
    process_identity: Optional[str] = Field(
        default=None,
        description=(
            "The agent's own process (runtime run, host, process number and start time; "
            "runtime_hosting.process_run), so other agents can prove whether it still runs. "
            "Set only by agents that are their own process (startup agents and the team lead); "
            "workers started inside another process leave it empty and their start record decides."
        ),
    )
    info_type: ControlType = Field(
        default=ControlType.STATUS_REQUEST_BASIC
    )  # specify type of info that is requested (STATUS_REQUEST_BASIC, STATUS_REQUEST_FULL)
    status_type: MessageMetaType = Field(
        ...,
        description="Indicates whether this is a request for status or a response to a request with own status.",
    )

    # The root task ids of the people's requests the agent's model turns ran for now or since its previous
    # record. Not a field: only the gateway's team view sets it, from the agent's signed record
    # (assistant_gateway.team_view.record_status), and only gateway code reads it. So no message can set it, no
    # dump or schema carries it, and one person's request ids never reach another person's status or a model.
    _request_task_ids: tuple[str, ...] = PrivateAttr(default=())

    @property
    def request_task_ids(self) -> tuple[str, ...]:
        return self._request_task_ids

    def with_request_task_ids(self, request_task_ids: tuple[str, ...]) -> "AgentStatus":
        """Set the ids read from the agent's signed record (the team view only); returns the status."""

        self._request_task_ids = tuple(request_task_ids)
        return self

    def get_id(self) -> str:
        return self.agent_status_id

    def model_post_init(self, _context: Any) -> None:
        if self.is_executing is None and self.is_busy is not None:
            self.is_executing = self.is_busy
        if self.is_busy is None and self.is_executing is not None:
            self.is_busy = self.is_executing


# Fields agents exchange for liveness checks (custom_agents.agent_liveness) that
# are never shown to a model or a person: process numbers and host names say
# nothing useful there.
AGENT_STATUS_RUNTIME_ONLY_FIELDS = frozenset({"process_identity"})


class AgentStatusMap(BaseModel):
    """Map of received AgentStatus messages"""

    message_class: Literal["AgentStatusMap"] = Field(
        default="AgentStatusMap", description="Agent Status Map"
    )
    agent_map: Dict[str, AgentStatus] = Field(default_factory=dict)


class SystemStatusMessage(BaseModel):
    """Message describing some system status information"""

    status_id: str = Field(
        default_factory=lambda: new_id("status_id"),
        description="Unique identifier for the task.",
    )
    message_class: Literal["SystemStatusMessage"] = Field(
        default="SystemStatusMessage", description="System Status Message"
    )
    system_status: str = Field(
        ...,
        description="Notification or status of the system communicated to the agent.",
    )

    def get_id(self) -> str:
        return self.status_id


class RuntimeWorkChildSummary(BaseModel):
    """Compact operator-facing state for one task in an execution graph."""

    task_id: str
    state: ProgressState
    target_agent_name: Optional[str] = None
    target_named_agent_type: Optional[str] = None
    last_updated_at: Optional[str] = None


class RuntimeWorkSummary(BaseModel):
    """One authenticated user's nonterminal execution root."""

    root_task_id: str
    state: ProgressState
    problem_statement: str = ""
    is_current: bool = False
    is_parallel: bool = False
    queue_position: Optional[int] = None
    session_key: Optional[str] = None
    conversation_id: Optional[str] = None
    objective_id: Optional[str] = None
    objective_work_session_id: Optional[str] = None
    plan_id: Optional[str] = None
    latest_activity_at: Optional[str] = None
    latest_activity: Optional[str] = None
    blocker: Optional[str] = None
    children: List[RuntimeWorkChildSummary] = Field(default_factory=list)


# A person's Objective control actions and the word each offers. The
# team services decide with these and the gateway words its replies with them.
PAUSE_OBJECTIVE = "pause_objective"
RESUME_OBJECTIVE = "resume_objective"
STOP_OBJECTIVE = "stop_objective"
ABANDON_OBJECTIVE = "abandon_objective"
DELETE_OBJECTIVE = "delete_objective"
OBJECTIVE_CONTROL_WORDS: dict[str, str] = {
    PAUSE_OBJECTIVE: "pause",
    RESUME_OBJECTIVE: "resume",
    STOP_OBJECTIVE: "stop",
    ABANDON_OBJECTIVE: "abandon",
    DELETE_OBJECTIVE: "delete",
}

# Reply codes of an Objective control.
# A code with details carries them after a colon, for example
# ``objective_control_incomplete:schedule:sched_1,policy:pol_2``.
OBJECTIVE_NOT_FOUND = "objective_not_found"
OBJECTIVE_OWNER_MISMATCH = "objective_owner_mismatch"
OBJECTIVE_CHANGED = "objective_changed"
OBJECTIVE_ACTION_UNAVAILABLE = "objective_action_unavailable"
OBJECTIVE_UPDATE_FAILED = "objective_update_failed"
OBJECTIVE_CONTROL_INCOMPLETE = "objective_control_incomplete"
OBJECTIVE_DELETION_INCOMPLETE = "objective_deletion_incomplete"
OBJECTIVE_DELETED = "objective_deleted"
OBJECTIVE_ALREADY_DELETED = "objective_already_deleted"
# The parts an incomplete reply names, as ``<part>:<id>``: a linked schedule
# or heartbeat item, the work policy, a task whose stop was not confirmed, or
# the Objective itself when it could not record which links changed.
OBJECTIVE_PART_SCHEDULE = "schedule"
OBJECTIVE_PART_HEARTBEAT = "heartbeat"
OBJECTIVE_PART_POLICY = "policy"
OBJECTIVE_PART_TASK = "task"
OBJECTIVE_PART_RECORD = "objective"


class RuntimeWorkCancellationReceipt(BaseModel):
    """Manager-confirmed result for one execution-root cancellation."""

    root_task_id: str
    confirmed: bool
    cancelled_task_count: int = 0
    stop_signals_sent: int = 0
    unconfirmed_worker_count: int = 0
    message: str = ""


class PinnedMemoryScopePayload(BaseModel):
    """Exact team or canonical-user scope for a pinned-memory result."""

    team_id: Optional[str] = None
    canonical_user_id: Optional[str] = None


class PinnedMemoryFactPayload(BaseModel):
    """An active pinned-memory fact as the gateway's memory controls show it.

    Built from a ``memory.*`` reply's fact (``assistant_gateway.pinned_memory_commands``).
    Where a fact came from (source chat, session, conversation, task, creator) and its
    internal UUID never leave storage: a Signal chat id is a phone number.
    Free-form metadata is left out of replies too; agent tools show it.
    """

    bank: Literal["coremem", "usermem"]
    team_id: str = ""
    canonical_user_id: str = ""
    memory_id: int = Field(ge=1)
    fact_text: str
    summary_text: Optional[str] = None
    valid_from_utc: str
    invalid_after_utc: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    created_at_utc: str
    updated_at_utc: str
    record_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    # Personal facts only: whether others in a group chat may hear it, and who said so
    # (ua_kernel.memory_sensitivity); both empty while nobody reviewed the fact.
    sensitivity: Optional[Literal["sensitive", "ordinary"]] = None
    marked_by: Optional[Literal["person", "agent"]] = None


class PinnedMemoryCommandResultPayload(BaseModel):
    """A memory command's result as the gateway renders it, built from the team services' typed reply."""

    ok: bool
    bank: Literal["coremem", "usermem"]
    action: Literal["list", "show", "create", "replace", "delete", "undo"]
    scope: PinnedMemoryScopePayload
    memory_id: Optional[int] = Field(default=None, ge=1)
    event_id: Optional[str] = None
    fact_preview: Optional[str] = None
    fact: Optional[PinnedMemoryFactPayload] = None
    facts: List[PinnedMemoryFactPayload] = Field(default_factory=list)
    range: List[int] = Field(default_factory=list)
    sort: Optional[str] = None
    total: Optional[int] = Field(default=None, ge=0)
    returned: Optional[int] = Field(default=None, ge=0)
    deleted: bool = False
    undone_event_id: Optional[str] = None
    undone_event_type: Optional[str] = None
    message: Optional[str] = None


PINNED_MEMORY_SORT_NEWEST = "newest"
# The memory service's sort names, as the message contract's memory.list names them
# (the team services and the gateway convert with it, in each direction).
PINNED_MEMORY_WIRE_SORTS = {
    "memory_id": "memory_id",
    PINNED_MEMORY_SORT_NEWEST: "newest",
    "valid_from_utc": "valid_from",
    "invalid_after_utc": "expires",
}
# What a person writes as an expiry to clear it; the memory service takes it as "no expiry".
PINNED_MEMORY_CLEAR_EXPIRY = "never"


class PinnedMemoryCommandPayload(BaseModel):
    """A parsed pinned-memory command in the gateway (chat grammar or Settings), before it becomes a ``memory.*`` body."""

    bank: Literal["coremem", "usermem"]
    action: Literal["list", "show", "create", "replace", "delete", "undo"]
    memory_id: Optional[int] = None
    event_id: Optional[str] = None
    fact_text: Optional[str] = None
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
    valid_from_utc: Optional[str] = None
    invalid_after_utc: Optional[str] = None
    timezone_name: Optional[str] = None
    sort: str = "memory_id"
    range_start: int = 1
    range_end: int = 50
    source_key: Optional[str] = None
    expected_record_digest: Optional[str] = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    sensitivity: Optional[Literal["sensitive", "ordinary"]] = None


class KnowledgeCommandAction(StrEnum):
    """What a person does on the Web Chat Knowledge page (a ``knowledge.*`` command to the team services)."""

    LIST = "list"
    READ = "read"
    HISTORY = "history"
    WRITE = "write"
    SAVE_ASK_CONVERSATION = "save_ask_conversation"
    ADD_NOTE = "add_note"
    ARCHIVE = "archive"
    REVERT = "revert"
    # Whether others in a group chat may hear about a personal page (ua_kernel.memory_sensitivity).
    MARK = "mark"
    LIST_CONTRIBUTIONS = "list_contributions"
    # How many of the person's proposals wait (the My proposals badge); only ``total`` is set.
    COUNT_CONTRIBUTIONS = "count_contributions"
    READ_CONTRIBUTION = "read_contribution"
    PUBLISH_CONTRIBUTION = "publish_contribution"
    WITHDRAW_CONTRIBUTION = "withdraw_contribution"


# Actions that only read; the rest change the knowledge base.
KNOWLEDGE_READ_ACTIONS = frozenset(
    {
        KnowledgeCommandAction.LIST,
        KnowledgeCommandAction.READ,
        KnowledgeCommandAction.HISTORY,
        KnowledgeCommandAction.LIST_CONTRIBUTIONS,
        KnowledgeCommandAction.COUNT_CONTRIBUTIONS,
        KnowledgeCommandAction.READ_CONTRIBUTION,
    }
)
# Actions on the person's own pending team contributions, not on a page space.
KNOWLEDGE_CONTRIBUTION_ACTIONS = frozenset(
    {
        KnowledgeCommandAction.LIST_CONTRIBUTIONS,
        KnowledgeCommandAction.COUNT_CONTRIBUTIONS,
        KnowledgeCommandAction.READ_CONTRIBUTION,
        KnowledgeCommandAction.PUBLISH_CONTRIBUTION,
        KnowledgeCommandAction.WITHDRAW_CONTRIBUTION,
    }
)
KNOWLEDGE_PAGE_SIZE = 20
# Maximum list page size allowed by knowledge.list (History reads up to 25; contract allows up to 50).
KNOWLEDGE_LIST_LIMIT_MAX = 50
# The message contract's bounds the browser's values must keep (knowledge.list ``offset``; JSON's safe integers).
KNOWLEDGE_OFFSET_MAX = 100_000
KNOWLEDGE_REVISION_MAX = 2**53 - 1
KnowledgeSpaceName = Literal["team", "personal"]


class KnowledgeCommandPayload(BaseModel):
    """One Knowledge page request from the browser. It names no person: the gateway
    sends it to the team services for the signed-in person
    (``assistant_gateway.application.knowledge_pages``), and ``personal`` always means
    that person's own pages. Its bounds are the message contract's, so a request the
    browser may make is one the gateway can send."""

    action: KnowledgeCommandAction
    space: KnowledgeSpaceName = "team"
    # Lists choose current or archived pages; merged names are never listed.
    status: Literal["active", "archived"] = "active"
    # The page's name within the space (``github-release-process``); empty for lists and new pages.
    page: str = Field(default="", max_length=240)
    query: str = Field(default="", max_length=400)
    tag: str = Field(default="", max_length=80)
    offset: int = Field(default=0, ge=0, le=KNOWLEDGE_OFFSET_MAX)
    limit: int = Field(default=KNOWLEDGE_PAGE_SIZE, ge=1, le=KNOWLEDGE_LIST_LIMIT_MAX)
    # read: an earlier revision to show; revert: the revision to restore.
    revision: int = Field(default=0, ge=0, le=KNOWLEDGE_REVISION_MAX)
    # The revision the person's change is based on (0 creates a page).
    base_revision: int = Field(default=0, ge=0, le=KNOWLEDGE_REVISION_MAX)
    title: str = Field(default="", max_length=1000)
    # Omitted keeps the existing summary; an explicit empty string clears it.
    summary: Optional[str] = Field(default=None, max_length=4000)
    body: str = Field(default="", max_length=500000)
    tags: Optional[List[str]] = Field(default=None, max_length=100)
    # Omitted keeps the existing topic_path; an explicit empty string clears it.
    topic_path: Optional[str] = Field(default=None, max_length=160)
    note: str = Field(default="", max_length=50000)
    # mark: what the person decided about one of their personal pages.
    sensitivity: Optional[Literal["sensitive", "ordinary"]] = None
    # mark: the page as the person was shown it (``KnowledgePageDetailPayload.record_digest``).
    record_digest: str = Field(default="", max_length=64)
    # The person saw the review flags and chose to save anyway.
    confirm_review: bool = False
    contribution_id: str = Field(default="", max_length=240)
    # publish_contribution: publish the person's edited version instead of the proposal as written.
    edited: bool = False


class KnowledgeEditorPayload(BaseModel):
    """Who made a change, as the browser shows it: ``label`` is an agent type, "You"
    or the person's name, which the gateway writes from the team services' editor
    (``assistant_gateway.application.knowledge_pages``). It carries no person id or
    reference."""

    kind: Literal["agent", "person", "system"]
    agent_type: str = ""
    label: str = ""


class KnowledgeAskConversationSummaryPayload(BaseModel):
    """Compact saved-Ask-conversation metadata shown in the Ask History list."""

    started_at: str
    ended_at: str
    message_count: int = Field(ge=1)
    part: Optional[int] = Field(default=None, ge=1)
    part_count: Optional[int] = Field(default=None, ge=2)
    last_page_title: str = ""


class KnowledgePageSummaryPayload(BaseModel):
    space: KnowledgeSpaceName
    page: str
    title: str
    page_type: str
    summary: str = ""
    tags: List[str] = Field(default_factory=list)
    topic_path: str = ""
    revision: int = Field(ge=1)
    status: Literal["active", "archived"]
    updated_at_utc: str
    # Search matches with the matched words in [brackets]; empty in plain lists.
    snippet: str = ""
    ask_conversation: Optional[KnowledgeAskConversationSummaryPayload] = None
    # A personal page's mark and who set it; both empty while nobody reviewed it, and for team pages.
    sensitivity: Literal["", "sensitive", "ordinary"] = ""
    marked_by: Literal["", "person", "agent"] = ""


class KnowledgeNotePayload(BaseModel):
    note_id: str
    body: str
    created_at_utc: str
    editor: KnowledgeEditorPayload


class KnowledgeLinkPayload(BaseModel):
    """One ``[[link]]`` in the shown text: as written, the page it opens, and whether that page exists."""

    written: str
    space: KnowledgeSpaceName
    page: str
    exists: bool


class KnowledgePageDetailPayload(KnowledgePageSummaryPayload):
    body: str
    # Page text with leading YAML front matter stripped by ``visual_language.design.strip_front_matter``
    # for classic read views; editors and diffs still use the verbatim stored ``body``.
    display_body: Optional[str] = None
    created_at_utc: str
    # Agents may not edit the page before this time (people may); empty when not frozen.
    frozen_until_utc: str = ""
    # The revision shown when it is not the current one (``read`` with ``revision``).
    shown_revision: int = Field(default=0, ge=0)
    last_editor: Optional[KnowledgeEditorPayload] = None
    backlinks: List[KnowledgePageSummaryPayload] = Field(default_factory=list)
    open_notes: List[KnowledgeNotePayload] = Field(default_factory=list)
    # The person's own pending proposals for this page.
    pending_contributions: int = Field(default=0, ge=0)
    # The page's current text and open notes, to send back when marking it; personal pages only.
    record_digest: str = ""
    # Where the ``[[links]]`` in the shown text lead.
    links: List[KnowledgeLinkPayload] = Field(default_factory=list)
    # The merged page's name the request used when it led here (``team/old-name``).
    redirected_from: str = ""


class KnowledgeRevisionPayload(BaseModel):
    revision: int = Field(ge=1)
    title: str
    status: Literal["active", "archived"]
    change_kind: str
    change_summary: str = ""
    created_at_utc: str
    editor: KnowledgeEditorPayload


class KnowledgeReviewFlagPayload(BaseModel):
    """Something on a team-bound change that needs a person's decision, or that
    is never stored. Kind, label and place only, never the matched text."""

    kind: str
    label: str
    # Which field it is in (title, summary, body, tags, note); empty when not tied to one.
    field: str = ""
    line: int = Field(default=0, ge=0)
    column: int = Field(default=0, ge=0)


class KnowledgeContributionPayload(BaseModel):
    """One of the person's own proposed team changes, with the page as it is now."""

    contribution_id: str
    kind: Literal["create", "edit", "note", "archive"]
    page: str
    title: str
    page_type: str
    summary: str = ""
    tags: List[str] = Field(default_factory=list)
    topic_path: str = ""
    body: str = ""
    display_body: Optional[str] = None
    change_summary: str = ""
    base_revision: int = Field(default=0, ge=0)
    agent_type: str = ""
    created_at_utc: str
    review_flags: List[KnowledgeReviewFlagPayload] = Field(default_factory=list)
    # The team page now, for before/after; absent for a proposed new page that does not exist.
    current: Optional[KnowledgePageDetailPayload] = None


class KnowledgeCommandResultPayload(BaseModel):
    action: KnowledgeCommandAction
    pages: List[KnowledgePageSummaryPayload] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    page: Optional[KnowledgePageDetailPayload] = None
    revisions: List[KnowledgeRevisionPayload] = Field(default_factory=list)
    contributions: List[KnowledgeContributionPayload] = Field(default_factory=list)
    contribution: Optional[KnowledgeContributionPayload] = None
    # Flags the person confirmed when saving.
    review_flags: List[KnowledgeReviewFlagPayload] = Field(default_factory=list)


class MovedTeamScheduleV1(BaseModel):
    """A team schedule that moved from a departed person to another administrator."""

    schedule_id: str
    schedule_name: str = ""
    new_owner_person_id: str


class PersonWorkOutcomeV1(BaseModel):
    """What the runtime did with one person's work and records during departure/restore.

    Counts are what this run changed; a repeat after everything was done
    reports zeros. ``problems`` names what could not be done, in plain words.
    """

    standing: Optional[PersonStanding] = None
    tasks_stopped: int = Field(default=0, ge=0)
    task_records_deleted: int = Field(default=0, ge=0)
    objectives_stopped: int = Field(default=0, ge=0)
    objectives_deleted: int = Field(default=0, ge=0)
    schedules_deleted: int = Field(default=0, ge=0)
    team_schedules_moved: List[MovedTeamScheduleV1] = Field(default_factory=list)
    memory_review_jobs_deleted: int = Field(default=0, ge=0)
    saved_ask_pages_deleted: int = Field(default=0, ge=0)
    held_record_count: int = Field(default=0, ge=0)
    restored_record_count: int = Field(default=0, ge=0)
    sandbox_deleted: bool = False
    problems: List[str] = Field(default_factory=list)
