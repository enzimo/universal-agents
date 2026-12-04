"""
Structured payload contracts used for Strands structured output.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator, model_validator
from pydantic.json_schema import (
    DEFAULT_REF_TEMPLATE,
    GenerateJsonSchema,
    JsonSchemaMode,
    JsonSchemaValue,
    SkipJsonSchema,
)
from pydantic_core import CoreSchema, core_schema

from custom_messages.enums import (
    RecoverablePauseTrigger,
    ScheduleManagementClass,
    TaskQueryDecision,
    TaskQueryReason,
)

from custom_messages.contracts.control_v1 import AgentStatus, ControlInstruction, NoOpMessage, SystemStatusMessage
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    SignupAutomationRequest,
    SignupAutomationResult,
)
from custom_messages.contracts.envelope_v1 import CommsMessage
from custom_messages.contracts.routing_v1 import ManagerEscalationContext, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage, new_schedule_id
from custom_messages.contracts.task_v1 import AfterActionReport, Task, TaskAnswer, TaskQueryChoiceOption, TaskQuery
from custom_messages.enums import MessageMetaType, RequesterType
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from storage.turn_attachments import INVENTORY_LIMIT


SCHEDULE_REQUIRES_CONTINUATION = (
    "schedule_message must be followed by a task_response or an action that waits for a result."
)
WORKER_RESULT_REQUIRES_RESPONSE = (
    "A manager_escalation with escalation_type=worker_result is a report TeamArchitect does not "
    "answer: end the same action batch with your own task_response (suppress_outbound_dispatch=true "
    "for a scheduled run). To ask TeamArchitect for a decision or help, use needs_user_input or "
    "needs_specialist_support instead."
)


def is_worker_result_escalation(action: Any) -> bool:
    """A worker's report to TeamArchitect (custom_agents.worker_result_reports)."""

    escalation = getattr(action, "escalation", None) or getattr(action, "manager_escalation", None)
    return getattr(escalation, "escalation_type", None) == "worker_result"


def _validate_action_batch_end(actions: List[Any]) -> None:
    """A saved schedule or a report is a side effect, not an answer to the accepted task."""
    if any(is_worker_result_escalation(action) for action in actions) and (
        actions[-1].action_type != "task_response"
    ):
        raise ValueError(WORKER_RESULT_REQUIRES_RESPONSE)
    if not any(action.action_type == "schedule_message" for action in actions):
        return
    continuations = {
        "task_response", "delegate_task", "manager_escalation", "task_query",
        "secure_credential_collection_request", "signup_automation_request",
    }
    if actions[-1].action_type not in continuations:
        raise ValueError(SCHEDULE_REQUIRES_CONTINUATION)


class StructuredTaskPayload(BaseModel):
    """
    Direct contract for a `Task` payload.

    Fill only the semantic task fields. Do not try to provide runtime-managed
    progress history.
    """

    message_class: Literal["Task"] = Field(default="Task", description="Always `Task`.")
    task_id: Optional[str] = Field(default=None, description="Reuse the existing task id when replying.")
    parent_task_id: Optional[str] = Field(default=None, description="Parent task id for subtasks.")
    task_type: MessageMetaType = Field(..., description="Required. `request` or `response`.")
    problem_statement: Optional[str] = Field(default=None, description="Required for task requests.")
    errors: Optional[List[str]] = Field(default=None, description="Optional error list.")
    task_plan: Optional[str] = Field(default=None, description="Optional high-level plan.")
    thoughts_info: Optional[Union[List[Any], str]] = Field(
        default=None,
        description="Optional notes relevant to the task.",
    )
    answer: Optional[Union[TaskAnswer, str]] = Field(
        default=None,
        description="Required for task responses. Prefer a `TaskAnswer` object.",
    )

    def to_task(self) -> Task:
        task_kwargs = self.model_dump(exclude_none=True)
        return Task(**task_kwargs)


class StructuredScheduledMessagePayload(BaseModel):
    """Direct contract for a `ScheduledMessage` payload.

    The runtime form of a model's ``schedule_message`` action, as the turn-action
    outbox saves it. ``schedule_id`` names the new schedule; the runtime assigns
    it (``ModelScheduledMessagePayload``), and the outbox only ever creates a
    schedule from this payload (``schedule_installation.create_schedule_from_turn_action``).
    """

    message_class: Literal["ScheduledMessage"] = Field(
        default="ScheduledMessage",
        description="Always `ScheduledMessage`.",
    )
    schedule_id: Optional[str] = Field(
        default=None,
        description="The new schedule's id, assigned by the runtime; never chosen by a model.",
    )
    payload: StructuredTaskPayload = Field(description="Required. The task to run when the schedule fires.")
    interval_ms: Optional[int] = Field(
        default=None,
        description="Optional fixed repeat interval in milliseconds.",
    )
    cron_expression: Optional[str] = Field(
        default=None,
        description="Optional cron expression.",
    )
    repeat_count: Optional[int] = Field(default=1, description="Optional repeat count. `null` means infinite.")
    next_fire_at: Optional[str] = Field(default=None, description="Optional next-fire timestamp.")
    created_at: Optional[str] = Field(default=None, description="Optional created-at timestamp.")
    enabled: Optional[bool] = Field(default=True, description="Optional enabled flag.")

    def to_scheduled_message(self) -> ScheduledMessage:
        schedule_kwargs = self.model_dump(exclude_none=True)
        schedule_kwargs["payload"] = self.payload.to_task()
        schedule_kwargs["management_class"] = ScheduleManagementClass.USER
        return ScheduledMessage(**schedule_kwargs)


def _turn_decision_force_prompt(
    tool_name: str, *, is_team_lead: bool, compatible: bool = False
) -> str:
    """Keep recovery instructions aligned with the selected role and schema."""
    credential_guidance = (
        '- To show a broker-owned credential, signup, manual-signup, or credential\n'
        '  deletion form, use `action_type="secure_credential_collection_request"` with\n'
        '  `actions[].secure_credential_collection_request`.\n'
        '- For approved signup automation, use `action_type="signup_automation_request"`\n'
        '  with `actions[].signup_automation_request`.'
        if is_team_lead
        else '- If you need a credential, sign-in, account, signup, or credential deletion,\n'
        '  use `action_type="manager_escalation"` with a task for TeamArchitect and\n'
        '  `actions[].escalation.escalation_type="needs_user_input"`. Describe what\n'
        '  setup is needed without secrets, then wait for TeamArchitect\'s reply.'
    )
    prompt = f"""
Call the `{tool_name}` structured-output tool now.
Do not answer in prose, Markdown, JSON text, or any other top-level text.
Choose exactly the action that matches the turn:
- For a normal answer to the current request, use `action_type="task_response"`
  and put the user-visible answer in `actions[].task.answer`.
- If you wrote, updated, saved, or generated a user-requested file or artifact,
  still finish with `action_type="task_response"` and summarize the file path,
  what changed, and any verification in `actions[].task.answer`.
- If this turn called `notify_user`, its tool result identifies text already
  sent to the user. In a later `task_response`, do not repeat that text
  verbatim; continue with only new details, caveats, or next steps.
- For a top-level timer/scheduled check that completed successfully but should
  not send anything to the user because nothing changed, use
  `action_type="task_response"`, set `suppress_outbound_dispatch=true`, and put
  a concise internal completion note in `actions[].task.answer`. Never set
  `suppress_outbound_dispatch=true` for delegated subtasks, direct user
  requests, or explicitly requested follow-up work; those turns must return a
  normal `task_response` to their requester. A recurring check sharing earlier
  conversation history is not, by itself, a follow-up request. Do not use bare `noop` to finish an accepted task.
- To ask the user for missing information, approval, or a blocking
  clarification, use `action_type="task_query"` with `query_type="request"` and
  put the question in `actions[].task_query.message`. If there are stable
  choices, include `choice_mode` (`single` or `multiple`) and `choices`.
- To answer an inbound TaskQuery, use `action_type="task_query"` with
  `query_type="response"` and put the answer in `actions[].task_query.message`.
- For delegated work, use `action_type="delegate_task"` with
  `actions[].task.problem_statement` and the exact specialist target on the action.
  Leave `actions[].attachment_ids` out to send this task's own files, set it to
  `[]` to send none, or list the attachment ids of the files to send. A file
  sent earlier in the conversation goes only when its id is listed.
- If you are a specialist or worker and need user input or another specialist,
  use `action_type="manager_escalation"` with a task for TeamArchitect and an
  `escalation` payload. Then wait for TeamArchitect's reply instead of
  contacting the user or another specialist directly.
- To hand TeamArchitect a worker-origin result (for example what a scheduled
  run changed), use `manager_escalation` with
  `escalation.escalation_type="worker_result"` and end the same batch with your
  own `task_response`. TeamArchitect does not answer a report; do not wait.
- To create a schedule, use `action_type="schedule_message"` with
  `actions[].scheduled_message`, followed by `task_response` to confirm it,
  or an action that waits for a result. A schedule cannot finish a task turn.
  This action only creates a new schedule. To change, pause, resume, turn off
  or remove an existing one, use the schedule tools.
{credential_guidance}
- If no outbound effect is needed outside an accepted task turn, use
  `action_type="noop"` with a concise reason.
If you already drafted prose or Markdown, put that text inside the chosen action
payload instead of sending it as top-level text.
Omit runtime-owned identifiers such as `task_id`, `parent_task_id`,
`task_query_id`, message ids, routing paths, task state, and execution history;
omit `requester_type` as well. The runtime fills reply linkage, requester
identity, and transport metadata.
""".strip()
    if compatible:
        label = "Fireworks compatibility" if tool_name == "FireworksModelAgentTurnDecision" else "compatibility"
        canonical_name = "ModelAgentTurnDecision" if is_team_lead else "ModelWorkerTurnDecision"
        prompt += (
            f"\nThis {label} tool uses a simpler provider-facing schema, "
            "but the runtime still validates the returned action batch through the "
            f"canonical {canonical_name} contract before executing any action. "
            "For task_response actions, put the user-visible answer in "
            "`actions[].task.answer`; never use `actions[].task.response`."
        )
    return prompt


MODEL_AGENT_TURN_DECISION_FORCE_PROMPT = _turn_decision_force_prompt(
    "ModelAgentTurnDecision", is_team_lead=True
)
MODEL_WORKER_TURN_DECISION_FORCE_PROMPT = _turn_decision_force_prompt(
    "ModelWorkerTurnDecision", is_team_lead=False
)
FIREWORKS_MODEL_AGENT_TURN_DECISION_FORCE_PROMPT = _turn_decision_force_prompt(
    "FireworksModelAgentTurnDecision", is_team_lead=True, compatible=True
)
COMPATIBLE_MODEL_AGENT_TURN_DECISION_FORCE_PROMPT = _turn_decision_force_prompt(
    "CompatibleModelAgentTurnDecision", is_team_lead=True, compatible=True
)
COMPATIBLE_WORKER_TURN_DECISION_FORCE_PROMPT = _turn_decision_force_prompt(
    "CompatibleWorkerTurnDecision", is_team_lead=False, compatible=True
)


_SCHEMA_IDENTIFIER_MAP_KEYS = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "mapping"}
)
_SCHEMA_LITERAL_DATA_KEYS = frozenset({"default", "const", "enum", "examples"})

# Contract fields hidden from model-facing JSON Schemas only (Pydantic validation,
# defaults, and internal contracts stay unchanged). Each entry must name an optional
# or defaulted field on the contract class; _validate_hidden_contract_schema_fields
# fails fast if a contract field is renamed, removed, or becomes required.
_HIDDEN_CONTRACT_SCHEMA_FIELDS: Mapping[type[BaseModel], frozenset[str]] = {
    AfterActionReport: frozenset(
        {
            "report_id",
            "message_class",
            "source_task_id",
            "parent_task_id",
            "source_agent_id",
            "source_agent_name",
            "source_named_agent_type",
        }
    ),
    # The reply_* fields are set by trusted code when a worker's protocol 1
    # task.question opens a lead escalation turn; the model never supplies them.
    ManagerEscalationContext: frozenset(
        {
            "escalation_id",
            "reply_question_id",
            "reply_worker_agent_id",
            "reply_worker_task_id",
        }
    ),
    SecureCredentialCollectionRequest: frozenset(
        {
            "message_class",
            "credential_request_id",
            "request_type",
            "parent_task_id",
        }
    ),
    SignupAutomationRequest: frozenset(
        {
            "message_class",
            "signup_request_id",
            "request_type",
            "parent_task_id",
        }
    ),
}


def _validate_hidden_contract_schema_fields(
    hidden_fields_by_model: Mapping[type[BaseModel], frozenset[str]],
) -> None:
    """Fail fast if a presentation-only hide entry names a missing or required field."""

    for model_cls, field_names in hidden_fields_by_model.items():
        for field_name in sorted(field_names):
            field_info = model_cls.model_fields.get(field_name)
            if field_info is None:
                raise ValueError(
                    f"Hidden schema field {model_cls.__name__}.{field_name} does not exist."
                )
            if field_info.is_required():
                raise ValueError(
                    f"Hidden schema field {model_cls.__name__}.{field_name} is required and cannot be hidden."
                )


_validate_hidden_contract_schema_fields(_HIDDEN_CONTRACT_SCHEMA_FIELDS)

# Presentation-only concise descriptions for embedded contract models in
# model-facing turn-decision JSON Schemas. Internal contracts under
# custom_messages/contracts/ and their schemas remain unchanged.
# Each value is (optional_class_description, {field_name: field_description}).
_CONTRACT_SCHEMA_DESCRIPTIONS: Mapping[
    type[BaseModel], tuple[Optional[str], Mapping[str, str]]
] = {
    AfterActionReport: (
        "Optional advisory non-blocking follow-up context for the manager.",
        {
            "summary": "Summary of proposed durable context.",
            "durable_context_candidates": "Durable lessons or constraints.",
            "risks_or_followups": "Risks or follow-ups.",
            "evidence_refs": "Supporting task-history, file, or URL refs.",
            "recommended_importance": "Suggested importance.",
        },
    ),
    ManagerEscalationContext: (
        None,
        {
            "escalation_type": "Escalation reason.",
            "source_task_id": "Source task id.",
            "source_schedule_id": "Source schedule id.",
            "source_agent_name": "Worker name.",
            "source_named_agent_type": "Worker agent type.",
            "original_requester": "Work origin class.",
            "target_specialist_type": "Target specialist for needs_specialist_support.",
            "choice_mode": "Choice mode for needs_user_input.",
            "choices": "Choice options for needs_user_input.",
            "proposed_config_changes": "Non-secret proposed config changes.",
        },
    ),
    TaskQueryChoiceOption: (
        "Choice option.",
        {
            "option_id": "Option id.",
            "label": "Option label.",
            "description": "Option explanation.",
            "recommended": "Recommended option.",
            "selected_by_default": "Start selected.",
        },
    ),
    SecureCredentialFieldSpec: (
        "Non-secret credential field spec.",
        {
            "name": "Field name (e.g. username).",
            "kind": "username, email, password, token, api_key, or custom.",
            "required": "Field is required.",
            "value": "Metadata value only; never secrets.",
            "generation_policy": "Secret generation policy.",
            "label": "Form field label.",
            "description": "Non-secret field help.",
            "placeholder": "Non-secret placeholder.",
            "form": "Form rendering hints.",
        },
    ),
    SecureCredentialCollectionRequest: (
        None,
        {
            "service_name": "Target service or site.",
            "signup_url": "Account/signup URL.",
            "credential_key": "Stable catalog key.",
            "display_name": "Display name.",
            "purpose": "Why the credential is needed.",
            "store_target": "Store target or source name.",
            "source": "Live source for credential_deletion.",
            "source_item_id": "Source item id for credential_deletion.",
            "source_item_name": "Source item name for credential_deletion when id is unavailable.",
            "template_reference": "Template reference.",
            "template_variant": "Non-secret template variant candidate.",
            "save_template_variant_on_approval": "Save template variant after approval.",
            "automation_steps": "Approved non-secret signup steps.",
            "user_approved": "User approved this request.",
            "continue_task": (
                "True to resume this task after form submission; "
                "false when the form completes the request and the runtime answers the person itself."
            ),
            "expires_at": (
                "Proposed timezone-aware UTC ISO-8601 auto-delete time with offset (e.g. Z) "
                "for temporary credentials (convert user time to UTC to pre-fill the form; "
                "person decides final expiry; never offer a reminder instead; "
                "omit for lasting credentials or deletions)."
            ),
        },
    ),
    SignupAutomationRequest: (
        "Approved signup automation request (no secrets).",
        {},
    ),
}


def _validate_contract_schema_descriptions(
    descriptions_by_model: Mapping[
        type[BaseModel], tuple[Optional[str], Mapping[str, str]]
    ],
    hidden_fields_by_model: Mapping[type[BaseModel], frozenset[str]],
) -> None:
    """Fail fast if a presentation-only description override names a missing or hidden field."""

    for model_cls, (_class_desc, field_descs) in descriptions_by_model.items():
        hidden = hidden_fields_by_model.get(model_cls, frozenset())
        for field_name in sorted(field_descs):
            if field_name not in model_cls.model_fields:
                raise ValueError(
                    f"Schema description override {model_cls.__name__}.{field_name} does not exist."
                )
            if field_name in hidden:
                raise ValueError(
                    f"Schema description override {model_cls.__name__}.{field_name} targets a hidden field."
                )


_validate_contract_schema_descriptions(
    _CONTRACT_SCHEMA_DESCRIPTIONS, _HIDDEN_CONTRACT_SCHEMA_FIELDS
)


def _strip_schema_titles_value(node: Any, *, in_identifier_map: bool = False) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if not in_identifier_map and key == "title":
                continue
            if not in_identifier_map and key in _SCHEMA_LITERAL_DATA_KEYS:
                out[key] = value
                continue
            out[key] = _strip_schema_titles_value(
                value,
                in_identifier_map=(
                    not in_identifier_map and key in _SCHEMA_IDENTIFIER_MAP_KEYS
                ),
            )
        return out
    if isinstance(node, list):
        return [_strip_schema_titles_value(item, in_identifier_map=False) for item in node]
    return node


def _strip_schema_titles(schema: JsonSchemaValue) -> JsonSchemaValue:
    """Remove JSON Schema ``title`` annotations without touching names or literal data."""

    out: JsonSchemaValue = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if key in _SCHEMA_LITERAL_DATA_KEYS:
            out[key] = value
            continue
        out[key] = _strip_schema_titles_value(
            value,
            in_identifier_map=(key in _SCHEMA_IDENTIFIER_MAP_KEYS),
        )
    return out


def _record_schema_ref(node: dict[str, Any], seen: set[str], *, ref_prefix: str) -> None:
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith(ref_prefix):
        seen.add(ref[len(ref_prefix) :])


def _collect_def_refs(
    node: Any,
    seen: set[str],
    *,
    ref_prefix: str,
    in_identifier_map: bool = False,
) -> None:
    if isinstance(node, dict):
        if not in_identifier_map:
            _record_schema_ref(node, seen, ref_prefix=ref_prefix)
        for key, value in node.items():
            if not in_identifier_map and key in _SCHEMA_LITERAL_DATA_KEYS:
                continue
            _collect_def_refs(
                value,
                seen,
                ref_prefix=ref_prefix,
                in_identifier_map=(
                    not in_identifier_map and key in _SCHEMA_IDENTIFIER_MAP_KEYS
                ),
            )
    elif isinstance(node, list):
        for item in node:
            _collect_def_refs(
                item, seen, ref_prefix=ref_prefix, in_identifier_map=False
            )


def _prune_unreferenced_defs(
    schema: JsonSchemaValue, *, ref_prefix: str
) -> JsonSchemaValue:
    """Drop ``$defs`` entries no longer reachable after presentation-only field hiding."""

    defs = schema.get("$defs")
    if not isinstance(defs, dict) or not defs:
        return schema

    root_without_defs = {key: value for key, value in schema.items() if key != "$defs"}
    reachable: set[str] = set()
    pending: set[str] = set()
    _collect_def_refs(root_without_defs, pending, ref_prefix=ref_prefix)
    while pending:
        name = pending.pop()
        if name in reachable or name not in defs:
            continue
        reachable.add(name)
        _collect_def_refs(defs[name], pending, ref_prefix=ref_prefix)

    if len(reachable) == len(defs):
        return schema

    out: JsonSchemaValue = dict(schema)
    kept_defs = {name: value for name, value in defs.items() if name in reachable}
    if kept_defs:
        out["$defs"] = kept_defs
    else:
        out.pop("$defs", None)
    return out


def _hide_schema_fields(target: JsonSchemaValue, hidden: frozenset[str]) -> None:
    """Remove presentation-hidden fields from a resolved object JSON Schema."""

    properties = target.get("properties")
    if isinstance(properties, dict):
        for field_name in hidden:
            properties.pop(field_name, None)
    required = target.get("required")
    if isinstance(required, list):
        kept_required = [name for name in required if name not in hidden]
        if kept_required:
            target["required"] = kept_required
        else:
            target.pop("required", None)


def _apply_schema_descriptions(
    target: JsonSchemaValue,
    desc_override: tuple[Optional[str], Mapping[str, str]],
) -> None:
    """Apply concise model-facing descriptions on a resolved object JSON Schema."""

    class_desc, field_descs = desc_override
    if class_desc is not None:
        target["description"] = class_desc
    properties = target.get("properties")
    if not isinstance(properties, dict):
        return
    for field_name, field_desc in field_descs.items():
        prop = properties.get(field_name)
        if isinstance(prop, dict):
            prop["description"] = field_desc


def _normalize_union_variant_tag(target: JsonSchemaValue, prop_name: str) -> None:
    """Drop redundant tag default beside const and require the tag property."""

    props = target.get("properties")
    if not isinstance(props, dict):
        return
    tag_schema = props.get(prop_name)
    if not (isinstance(tag_schema, dict) and "const" in tag_schema):
        return
    if tag_schema.get("default") == tag_schema["const"]:
        tag_schema.pop("default", None)
    required = target.get("required")
    if isinstance(required, list):
        if prop_name not in required:
            required.append(prop_name)
    else:
        target["required"] = [prop_name]


class _TurnDecisionJsonSchema(GenerateJsonSchema):
    """Presentation-only JSON Schema generator for model-facing turn decisions.

    Strips Pydantic's automatic ``title`` annotations, hides runtime-owned
    fields on embedded contract models (``_HIDDEN_CONTRACT_SCHEMA_FIELDS``),
    shortens embedded contract descriptions (``_CONTRACT_SCHEMA_DESCRIPTIONS``),
    drops OpenAPI ``discriminator`` blocks plus redundant ``default`` beside
    each union variant's ``action_type`` ``const``, and marks ``action_type``
    required on every union variant, while leaving internal message contracts
    and Pydantic validation unchanged.
    """

    hidden_contract_fields: Mapping[type[BaseModel], frozenset[str]] = (
        _HIDDEN_CONTRACT_SCHEMA_FIELDS
    )
    contract_descriptions: Mapping[
        type[BaseModel], tuple[Optional[str], Mapping[str, str]]
    ] = _CONTRACT_SCHEMA_DESCRIPTIONS

    def model_schema(self, schema: core_schema.ModelSchema) -> JsonSchemaValue:
        json_schema = super().model_schema(schema)
        model_cls = schema["cls"]
        if not (isinstance(model_cls, type) and issubclass(model_cls, BaseModel)):
            return json_schema
        hidden = self.hidden_contract_fields.get(model_cls)
        desc_override = self.contract_descriptions.get(model_cls)
        if not hidden and desc_override is None:
            return json_schema
        target = self.resolve_ref_schema(json_schema)
        if hidden:
            _validate_hidden_contract_schema_fields({model_cls: hidden})
            _hide_schema_fields(target, hidden)
        if desc_override is not None:
            _apply_schema_descriptions(target, desc_override)
        return json_schema

    def tagged_union_schema(
        self, schema: core_schema.TaggedUnionSchema
    ) -> JsonSchemaValue:
        json_schema = super().tagged_union_schema(schema)
        # Strands inlines and removes $defs when building tool specs, leaving
        # OpenAPI discriminator.mapping pointers dangling; oneOf + each variant's
        # action_type const still identifies every variant uniquely.
        discriminator = json_schema.pop("discriminator", None)
        prop_name = (
            discriminator.get("propertyName")
            if isinstance(discriminator, dict)
            else None
        )
        if isinstance(prop_name, str):
            for choice in json_schema.get("oneOf", ()):
                if isinstance(choice, dict):
                    _normalize_union_variant_tag(
                        self.resolve_ref_schema(choice), prop_name
                    )
        return json_schema

    def generate(
        self,
        schema: CoreSchema,
        mode: JsonSchemaMode = "validation",
    ) -> JsonSchemaValue:
        json_schema = super().generate(schema, mode=mode)
        if "{model}" in self.ref_template:
            ref_prefix = self.ref_template.split("{model}", 1)[0]
            json_schema = _prune_unreferenced_defs(json_schema, ref_prefix=ref_prefix)
        return _strip_schema_titles(json_schema)


class _ModelTurnSchemaBase(BaseModel):
    """Base class for model-facing turn-decision models using ``_TurnDecisionJsonSchema``.

    Strands (``convert_pydantic_to_tool_spec``) and the provider libraries
    (Anthropic, Bedrock, Gemini) call ``cls.model_json_schema()`` with no
    arguments, so swapping the default generator on the class is the only way
    the trimmed schema reaches every provider path. Every model-facing
    turn-decision and payload class must inherit from this base so it receives
    the presentation-only generator.
    """

    @classmethod
    def model_json_schema(
        cls,
        by_alias: bool = True,
        ref_template: str = DEFAULT_REF_TEMPLATE,
        schema_generator: type[GenerateJsonSchema] = _TurnDecisionJsonSchema,
        mode: JsonSchemaMode = "validation",
        *,
        union_format: Literal["any_of", "primitive_type_array"] = "any_of",
    ) -> Dict[str, Any]:
        return super().model_json_schema(
            by_alias=by_alias,
            ref_template=ref_template,
            schema_generator=schema_generator,
            mode=mode,
            union_format=union_format,
        )


def _require_agent_turn_decision_selector(schema: Dict[str, Any]) -> None:
    """Keep the compatibility selector required and provider-constrained."""

    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return
    selector = properties.get("selected_message_type")
    if not isinstance(selector, dict):
        return
    selector.pop("default", None)
    selector["type"] = "string"
    selector["enum"] = ["AgentTurnDecision"]
    required = schema.setdefault("required", [])
    if "selected_message_type" not in required:
        required.append("selected_message_type")


class ModelTaskRequestPayload(_ModelTurnSchemaBase):
    """Task request payload."""

    model_config = ConfigDict(extra="forbid")

    problem_statement: str = Field(description="Task instructions.")
    task_plan: Optional[str] = Field(default=None, description="High-level plan.")
    thoughts_info: Optional[Union[List[Any], str]] = Field(
        default=None,
        description="Task notes.",
    )

    def to_structured_task_payload(self) -> StructuredTaskPayload:
        return StructuredTaskPayload(
            task_type=MessageMetaType.REQUEST,
            problem_statement=self.problem_statement,
            task_plan=self.task_plan,
            thoughts_info=self.thoughts_info,
        )


class ModelTaskAnswer(_ModelTurnSchemaBase):
    """Structured task answer."""

    model_config = ConfigDict(extra="forbid")

    message_class: SkipJsonSchema[Literal["TaskAnswer"]] = Field(
        default="TaskAnswer", description="Task Answer"
    )
    answer: str = Field(description="Final answer text.")
    tools_used: List[str] = Field(
        default_factory=list, description="Tools used."
    )

    def to_task_answer(self) -> TaskAnswer:
        return TaskAnswer(answer=self.answer, tools_used=list(self.tools_used))


class ModelTaskResponsePayload(_ModelTurnSchemaBase):
    """Task response payload."""

    model_config = ConfigDict(extra="forbid")

    answer: Union[ModelTaskAnswer, str] = Field(description="User-visible answer or TaskAnswer.")
    errors: Optional[List[str]] = Field(default=None, description="Errors.")
    task_plan: Optional[str] = Field(default=None, description="Plan summary.")
    thoughts_info: Optional[Union[List[Any], str]] = Field(
        default=None,
        description="Response notes.",
    )

    @field_validator("answer", mode="before")
    @classmethod
    def _coerce_task_answer(cls, value: Any) -> Any:
        if isinstance(value, TaskAnswer):
            if value.attachments:
                raise ValueError("Model task responses cannot carry attachments directly")
            return ModelTaskAnswer(answer=value.answer, tools_used=list(value.tools_used))
        return value

    def to_structured_task_payload(self) -> StructuredTaskPayload:
        answer = self.answer.to_task_answer() if isinstance(self.answer, ModelTaskAnswer) else self.answer
        return StructuredTaskPayload(
            task_type=MessageMetaType.RESPONSE,
            answer=answer,
            errors=self.errors,
            task_plan=self.task_plan,
            thoughts_info=self.thoughts_info,
        )


class ModelTaskQueryPayload(_ModelTurnSchemaBase):
    """TaskQuery payload."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query_type: MessageMetaType = Field(description="`request` or `response`.")
    message: str = Field(
        min_length=1,
        description="Non-empty query or response text.",
    )
    query_reason: Optional[TaskQueryReason] = Field(
        default=None,
        description="Query reason.",
    )
    allowed_decisions: Optional[List[TaskQueryDecision]] = Field(
        default=None,
        description="Allowed pause decisions.",
    )
    recoverable_pause_trigger: Optional[RecoverablePauseTrigger] = Field(
        default=None,
        description="Recoverable pause trigger.",
    )
    choice_mode: Optional[Literal["single", "multiple"]] = Field(
        default=None,
        description="Choice mode.",
    )
    choices: Optional[List[TaskQueryChoiceOption]] = Field(
        default=None,
        description="Choice options.",
    )
    allow_free_text: Optional[bool] = Field(
        default=None,
        description="Allow free-text replies with choices.",
    )
    selected_choice_ids: Optional[List[str]] = Field(
        default=None,
        description="Selected option ids (for responses).",
    )

    def to_task_query(self) -> TaskQuery:
        query_kwargs = self.model_dump(exclude_none=True)
        return TaskQuery(**query_kwargs)


# It has no schedule id, so the action can only create. Before 2026-10-20 it
# took one and the store saved over the schedule with that id, owner included,
# so one person's request could replace another person's schedule. Existing
# schedules change only through the schedule tools, which check the owner and
# the version the model read.
class ModelScheduledMessagePayload(_ModelTurnSchemaBase):
    """New schedule payload; use schedule tools to edit existing schedules."""

    model_config = ConfigDict(extra="forbid")

    payload: ModelTaskRequestPayload = Field(description="Task to run when fired.")
    interval_ms: Optional[int] = Field(
        default=None,
        description="Repeat interval in ms.",
    )
    cron_expression: Optional[str] = Field(
        default=None,
        description="Cron expression.",
    )
    repeat_count: Optional[int] = Field(default=1, description="Repeat count (`null` = infinite).")
    next_fire_at: Optional[str] = Field(
        default=None,
        description="ISO-8601 UTC next or one-time fire time.",
    )
    created_at: SkipJsonSchema[Optional[str]] = Field(
        default=None, description="Optional created-at timestamp."
    )
    enabled: Optional[bool] = Field(default=True, description="Enabled flag.")

    def to_structured_scheduled_message_payload(self) -> StructuredScheduledMessagePayload:
        # The runtime names the new schedule before the outbox saves the action,
        # so running the saved action again finds the schedule it created
        # instead of creating a second one.
        return StructuredScheduledMessagePayload(
            schedule_id=new_schedule_id(),
            payload=self.payload.to_structured_task_payload(),
            interval_ms=self.interval_ms,
            cron_expression=self.cron_expression,
            repeat_count=self.repeat_count,
            next_fire_at=self.next_fire_at,
            created_at=self.created_at,
            enabled=self.enabled,
        )


class StructuredLLMResponse(BaseModel):
    """
    Direct output contract for structured replies.

    Instructions:
    - Never submit an empty object. `{}` is invalid.
    - Set `selected_message_type`.
    - Fill exactly one matching payload field.
    - Leave every other payload field empty.
    - If `selected_message_type` is `Task`, you MUST populate the top-level
      `task` object. Put `task_type`, `task_id`, `problem_statement`, `answer`,
      and other Task fields inside `task`; never place them beside
      `selected_message_type`.
    - For delegated Task requests, routing metadata is a sibling of `task`.
      Set `target_named_agent_type` or `target_agent_name` at this
      `StructuredLLMResponse` top level, never inside the `task` object.
    - For replies, focus on the payload; the runtime handles correlation and final routing.
    - Do not emit `AgentCreationRequest` here. Agent creation is a tool-side action in
      the current runtime (`instantiate_agent(...)` / `instantiate_team_template(...)`).
    """

    selected_message_type: Literal[
        "AgentStatus",
        "ControlInstruction",
        "NoOpMessage",
        "ScheduledMessage",
        "SecureCredentialCollectionRequest",
        "SecureCredentialCollectionResult",
        "SignupAutomationRequest",
        "SignupAutomationResult",
        "SystemStatusMessage",
        "Task",
        "TaskQuery",
    ] = Field(
        description=(
            "Always required. Never call StructuredLLMResponse with an empty object. Pick the outgoing "
            "message type. After choosing it, populate exactly one matching payload field with the same "
            "semantic name, e.g. choose `Task` and populate the top-level `task` object."
        )
    )
    agent_status: Optional[AgentStatus] = Field(
        default=None,
        description="Set this only when `selected_message_type` is `AgentStatus`.",
    )
    control_instruction: Optional[ControlInstruction] = Field(
        default=None,
        description="Set this only when `selected_message_type` is `ControlInstruction`.",
    )
    no_op_message: Optional[NoOpMessage] = Field(
        default=None,
        description="Set this only when `selected_message_type` is `NoOpMessage`.",
    )
    scheduled_message: Optional[StructuredScheduledMessagePayload] = Field(
        default=None,
        description="Set this only when `selected_message_type` is `ScheduledMessage`.",
    )
    secure_credential_collection_request: Optional[SecureCredentialCollectionRequest] = Field(
        default=None,
        description=(
            "Set this only when `selected_message_type` is `SecureCredentialCollectionRequest`. "
            "Use this when a task needs named credentials or approved signup/manual fallback. "
            "When the person wants a temporary credential, set `expires_at` (timezone-aware UTC) "
            "to pre-fill automatic deletion on the form instead of offering a reminder; the person "
            "decides the final expiry on the form. "
            "The gateway creates and sends the broker form URL only for this structured request; "
            "do not return a normal Task response claiming a form is ready. Never include raw "
            "passwords, tokens, generated secrets, TOTP seeds, or credential files."
        ),
    )
    secure_credential_collection_result: Optional[SecureCredentialCollectionResult] = Field(
        default=None,
        description="Set this only when `selected_message_type` is `SecureCredentialCollectionResult`.",
    )
    signup_automation_request: Optional[SignupAutomationRequest] = Field(
        default=None,
        description=(
            "Set this only when `selected_message_type` is `SignupAutomationRequest`. "
            "Only use after explicit user approval; secret fields are broker-owned."
        ),
    )
    signup_automation_result: Optional[SignupAutomationResult] = Field(
        default=None,
        description="Set this only when `selected_message_type` is `SignupAutomationResult`.",
    )
    system_status_message: Optional[SystemStatusMessage] = Field(
        default=None,
        description="Set this only when `selected_message_type` is `SystemStatusMessage`.",
    )
    task: Optional[StructuredTaskPayload] = Field(
        default=None,
        description=(
            "Required when `selected_message_type` is `Task`. This must be a nested object containing "
            "Task fields such as `task_type`, `task_id`, `problem_statement`, and `answer`. Do not put "
            "`task_type`, `task_id`, or `answer` at the StructuredLLMResponse top level. Do not put "
            "`target_named_agent_type`, `target_agent_name`, `requester_type`, "
            "or `msg_meta` inside `task`; those routing fields belong at the StructuredLLMResponse top level."
        ),
    )
    task_query: Optional[TaskQuery] = Field(
        default=None,
        description="Set this only when `selected_message_type` is `TaskQuery`.",
    )
    after_action_report: Optional[AfterActionReport] = Field(
        default=None,
        description=(
            "Optional non-blocking follow-up report. Only set this with a terminal "
            "`Task` response when durable, non-obvious context should be sent to the manager after the answer."
        ),
    )
    target_named_agent_type: Optional[str] = Field(
        default=None,
        description=(
            "Optional top-level sibling of `task`. For a new request, name the specialist queue to handle it, "
            "for example `CodeWritingAgent`. Do not place this field inside `task`."
        ),
    )
    target_agent_name: Optional[str] = Field(
        default=None,
        description=(
            "Optional top-level sibling of `task`. For a new request, target one specific agent by name. "
            "Do not place this field inside `task`."
        ),
    )
    requester_type: Optional[RequesterType] = Field(
        default=None,
        description="Optional semantic requester type for the outgoing message.",
    )
    msg_meta: Optional[MessageMeta] = Field(
        default=None,
        description="Optional metadata. Prefer the flat routing fields above for task delegation.",
    )

    @classmethod
    def _payload_field_by_type(cls) -> Dict[str, str]:
        return {
            "AgentStatus": "agent_status",
            "ControlInstruction": "control_instruction",
            "NoOpMessage": "no_op_message",
            "ScheduledMessage": "scheduled_message",
            "SecureCredentialCollectionRequest": "secure_credential_collection_request",
            "SecureCredentialCollectionResult": "secure_credential_collection_result",
            "SignupAutomationRequest": "signup_automation_request",
            "SignupAutomationResult": "signup_automation_result",
            "SystemStatusMessage": "system_status_message",
            "Task": "task",
            "TaskQuery": "task_query",
        }

    @model_validator(mode="after")
    def validate_selected_payload(self) -> "StructuredLLMResponse":
        payload_map = self._payload_field_by_type()
        expected_field = payload_map[self.selected_message_type]
        populated_fields = [field_name for field_name in payload_map.values() if getattr(self, field_name) is not None]

        if getattr(self, expected_field) is None:
            raise ValueError(
                f"{expected_field} must be populated when selected_message_type is {self.selected_message_type}."
            )

        extra_fields = [field_name for field_name in populated_fields if field_name != expected_field]
        if extra_fields:
            raise ValueError(
                f"Only {expected_field} may be populated when selected_message_type is {self.selected_message_type}; "
                f"found extra payload fields: {', '.join(extra_fields)}."
            )

        if self.after_action_report is not None:
            if self.selected_message_type != "Task" or self.task is None or self.task.task_type != MessageMetaType.RESPONSE:
                raise ValueError("after_action_report may only accompany a terminal Task response.")

        return self

    @model_validator(mode="before")
    @classmethod
    def normalize_misnested_task_routing(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("selected_message_type") != "Task":
            return data
        task_payload = data.get("task")
        if not isinstance(task_payload, dict):
            return data

        normalized = dict(data)
        normalized_task = dict(task_payload)
        nested_meta = normalized_task.get("msg_meta")

        def nested_meta_value(field_name: str) -> Any:
            if isinstance(nested_meta, dict):
                return nested_meta.get(field_name)
            return getattr(nested_meta, field_name, None)

        promotions = {
            "target_named_agent_type": cls._first_present(
                normalized_task.get("target_named_agent_type"),
                normalized_task.get("to_named_agent_type"),
                nested_meta_value("to_named_agent_type"),
            ),
            "target_agent_name": cls._first_present(
                normalized_task.get("target_agent_name"),
                normalized_task.get("to_agent_name"),
                nested_meta_value("to_agent_name"),
            ),
            "requester_type": cls._first_present(
                normalized_task.get("requester_type"),
                nested_meta_value("requester_type"),
            ),
        }

        for field_name, nested_value in promotions.items():
            normalized[field_name] = cls._reconcile_field(
                field_name,
                normalized.get(field_name),
                nested_value,
            )
        if normalized.get("msg_meta") is None and nested_meta is not None:
            normalized["msg_meta"] = nested_meta

        for field_name in (
            "target_named_agent_type",
            "target_agent_name",
            "to_named_agent_type",
            "to_agent_name",
            "requester_type",
            "msg_meta",
        ):
            normalized_task.pop(field_name, None)
        normalized["task"] = normalized_task
        return normalized

    @staticmethod
    def _first_present(*values: Any) -> Any:
        for value in values:
            if value is not None:
                return value
        return None

    @staticmethod
    def _reconcile_field(field_name: str, outer_value: Any, nested_value: Any) -> Any:
        if nested_value is None:
            return outer_value
        if outer_value is None:
            return nested_value
        if outer_value != nested_value:
            raise ValueError(
                f"Conflicting routing metadata for {field_name}: top-level value {outer_value!r} "
                f"does not match nested task value {nested_value!r}."
            )
        return outer_value

    def to_comms_message(self) -> CommsMessage:
        payload_field = self._payload_field_by_type()[self.selected_message_type]
        payload = getattr(self, payload_field)
        if isinstance(payload, StructuredTaskPayload):
            payload = payload.to_task()
        elif isinstance(payload, StructuredScheduledMessagePayload):
            payload = payload.to_scheduled_message()
        synthesized_meta = self.msg_meta.model_copy(deep=True) if self.msg_meta else MessageMeta()
        if self.target_named_agent_type is not None:
            synthesized_meta.to_named_agent_type = self.target_named_agent_type
        if self.target_agent_name is not None:
            synthesized_meta.to_agent_name = self.target_agent_name
        if self.requester_type is not None:
            synthesized_meta.requester_type = self.requester_type

        return CommsMessage(
            msg_content=payload,
            msg_meta=(
                synthesized_meta
                if synthesized_meta.model_dump(exclude_none=True, exclude_defaults=True)
                else None
            ),
        )


# Which files a delegated task gets (``conversation_attachments.delegated_files``):
# the model names attachment ids only, never records or storage paths. The same
# text on every model-facing delegation variant and the runtime action.
DELEGATION_ATTACHMENT_IDS_DESCRIPTION = (
    f"Attachment ids for the delegated task (never file paths, max {INVENTORY_LIMIT}). "
    "Leave it out to send this task's own files; [] sends none; a list sends exactly those files. "
    "An id this task may not use fails the delegation."
)
_SECURE_CREDENTIAL_COLLECTION_REQUEST_DESCRIPTION = (
    "Gateway credential collection, signup, or deletion request. "
    "Use flow='credential_deletion' for user-confirmed deletion forms."
)
# One id as a model names it: surrounding spaces removed, never empty.
DelegatedAttachmentId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ModelDelegateTaskAction(_ModelTurnSchemaBase):
    """Delegate a task."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["delegate_task"] = "delegate_task"
    task: ModelTaskRequestPayload = Field(description="Task to delegate.")
    target_named_agent_type: Optional[str] = Field(default=None, description="Target specialist type.")
    target_agent_name: Optional[str] = Field(default=None, description="Specific target agent name.")
    check_back_after_minutes: Optional[float] = Field(
        default=None,
        ge=1,
        le=10080,
        description="Minutes before waking to check unfinished delegated tasks; omit to wait until all end or one fails.",
    )
    manager_escalation: SkipJsonSchema[Optional[ManagerEscalationContext]] = Field(
        default=None,
        description="Worker escalation metadata for TeamArchitect.",
    )
    attachment_ids: Optional[List[DelegatedAttachmentId]] = Field(
        default=None,
        max_length=INVENTORY_LIMIT,
        description=DELEGATION_ATTACHMENT_IDS_DESCRIPTION,
    )

    def to_runtime_action(self) -> "DelegateTaskAction":
        target_named_agent_type = self.target_named_agent_type
        if self.manager_escalation is not None and not target_named_agent_type and not self.target_agent_name:
            target_named_agent_type = TEAM_ARCHITECT_AGENT_TYPE
        return DelegateTaskAction(
            task=self.task.to_structured_task_payload(),
            target_named_agent_type=target_named_agent_type,
            target_agent_name=self.target_agent_name,
            check_back_after_minutes=self.check_back_after_minutes,
            manager_escalation=self.manager_escalation,
            attachment_ids=self.attachment_ids,
        )


# TeamLead never escalates to itself, so ModelDelegateTaskAction hides
# manager_escalation from TeamLead's JSON Schema (while still accepting it if
# supplied). Specialists use delegate_task with manager_escalation when they
# must pass explicit attachment_ids to TeamArchitect, so the worker subclass
# keeps the field visible in the schema.
class ModelWorkerDelegateTaskAction(ModelDelegateTaskAction):
    """Delegate a task."""

    manager_escalation: Optional[ManagerEscalationContext] = Field(
        default=None,
        description="Worker escalation metadata for TeamArchitect.",
    )


class ModelManagerEscalationAction(_ModelTurnSchemaBase):
    """For specialists: escalate to TeamArchitect."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["manager_escalation"] = "manager_escalation"
    task: ModelTaskRequestPayload = Field(
        description="Task for TeamArchitect describing the decision, help, or result."
    )
    escalation: ManagerEscalationContext = Field(description="Escalation metadata.")

    def to_runtime_action(self) -> "DelegateTaskAction":
        return DelegateTaskAction(
            task=self.task.to_structured_task_payload(),
            target_named_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
            requester_type=RequesterType.AGENT_REQUESTER,
            manager_escalation=self.escalation,
        )


class ModelTaskResponseAction(_ModelTurnSchemaBase):
    """Return final task answer."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["task_response"] = "task_response"
    task: ModelTaskResponsePayload = Field(description="Task response payload.")
    suppress_outbound_dispatch: bool = Field(
        default=False,
        description=(
            "True only for silent top-level timer/scheduled checks; "
            "never for subtasks, direct user requests, or follow-ups."
        ),
    )
    after_action_report: Optional[AfterActionReport] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_flat_response_payload(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value

        task_value = value.get("task")
        if isinstance(task_value, dict):
            return value
        if task_value is not None and not isinstance(task_value, str):
            return value

        normalized = dict(value)
        task_payload: dict[str, Any] = {}
        if isinstance(task_value, str):
            task_payload["answer"] = task_value
            normalized.pop("task", None)
        elif "task" in normalized:
            normalized.pop("task", None)

        for field_name in ("answer", "errors", "task_plan", "thoughts_info"):
            if field_name in normalized:
                task_payload[field_name] = normalized.pop(field_name)

        if task_payload:
            normalized["task"] = task_payload
        return normalized

    def to_runtime_action(self) -> "TaskResponseAction":
        return TaskResponseAction(
            task=self.task.to_structured_task_payload(),
            suppress_outbound_dispatch=self.suppress_outbound_dispatch,
            after_action_report=self.after_action_report,
        )


class ModelTaskQueryAction(_ModelTurnSchemaBase):
    """Send or answer a TaskQuery."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["task_query"] = "task_query"
    task_query: ModelTaskQueryPayload

    def to_runtime_action(self) -> "TaskQueryAction":
        return TaskQueryAction(task_query=self.task_query.to_task_query())


class ModelScheduleMessageAction(_ModelTurnSchemaBase):
    """Create a new schedule."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["schedule_message"] = "schedule_message"
    scheduled_message: ModelScheduledMessagePayload

    def to_runtime_action(self) -> "ScheduleMessageAction":
        return ScheduleMessageAction(
            scheduled_message=self.scheduled_message.to_structured_scheduled_message_payload()
        )


class ModelSecureCredentialCollectionAction(_ModelTurnSchemaBase):
    """Open a gateway credential or deletion form."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["secure_credential_collection_request"] = "secure_credential_collection_request"
    secure_credential_collection_request: SecureCredentialCollectionRequest = Field(
        description=_SECURE_CREDENTIAL_COLLECTION_REQUEST_DESCRIPTION
    )

    def to_runtime_action(self) -> "SecureCredentialCollectionAction":
        return SecureCredentialCollectionAction(
            secure_credential_collection_request=self.secure_credential_collection_request
        )


class ModelSignupAutomationAction(_ModelTurnSchemaBase):
    """Run approved signup automation."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["signup_automation_request"] = "signup_automation_request"
    signup_automation_request: SignupAutomationRequest

    def to_runtime_action(self) -> "SignupAutomationAction":
        return SignupAutomationAction(signup_automation_request=self.signup_automation_request)


class ModelNoOpAction(_ModelTurnSchemaBase):
    """No outbound action."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["noop"] = "noop"
    reason: str = Field(default="No runtime action requested.")

    def to_runtime_action(self) -> "NoOpAction":
        return NoOpAction(reason=self.reason)


ModelTurnAction = Annotated[
    Union[
        ModelDelegateTaskAction,
        ModelManagerEscalationAction,
        ModelTaskResponseAction,
        ModelTaskQueryAction,
        ModelScheduleMessageAction,
        ModelSecureCredentialCollectionAction,
        ModelSignupAutomationAction,
        ModelNoOpAction,
    ],
    Field(discriminator="action_type"),
]


_SUMMARY_FOR_HISTORY_DESCRIPTION = "Brief reason these actions were chosen."
_COMPATIBLE_TASK_QUERY_DESCRIPTION = (
    "Required for task_query (non-empty message, query_type request/response); "
    "never an empty object."
)


class ModelAgentTurnDecision(_ModelTurnSchemaBase):
    """Ordered runtime action batch."""

    model_config = ConfigDict(extra="forbid")

    selected_message_type: Literal["AgentTurnDecision"] = Field(
        default="AgentTurnDecision",
        description="Always `AgentTurnDecision`.",
    )
    actions: List[ModelTurnAction] = Field(
        min_length=1,
        description="Ordered actions run sequentially.",
    )
    summary_for_history: Optional[str] = Field(
        default=None,
        description=_SUMMARY_FOR_HISTORY_DESCRIPTION,
    )

    @model_validator(mode="after")
    def validate_action_order(self) -> "ModelAgentTurnDecision":
        _validate_action_batch_end(self.actions)
        terminal_response_indexes = [
            index for index, action in enumerate(self.actions)
            if isinstance(action, ModelTaskResponseAction)
        ]
        if terminal_response_indexes and terminal_response_indexes[-1] != len(self.actions) - 1:
            raise ValueError("task_response must be the final action in the ordered batch.")
        if len(terminal_response_indexes) > 1:
            raise ValueError("Only one task_response action is allowed in a batch.")
        return self

    def to_runtime_decision(self) -> "StructuredAgentTurnDecision":
        return StructuredAgentTurnDecision(
            actions=[action.to_runtime_action() for action in self.actions],
            summary_for_history=self.summary_for_history,
        )


# Only TeamArchitect may ask the person for anything (ADR-018), so specialists
# get a turn answer without the credential-form and signup actions: a worker
# that needs a credential, sign-in or account escalates with
# ``manager_escalation`` (needs_user_input) and TeamArchitect sets it up with
# ``set_up_tools`` or its credential form. Before 2026-10-07 workers had these
# actions; their requests went to the delegating agent, which had no handler and
# dropped them, and the worker waited until the watchdog failed its task.
WORKER_EXCLUDED_ACTION_TYPES = frozenset(
    {"secure_credential_collection_request", "signup_automation_request"}
)

ModelWorkerTurnAction = Annotated[
    Union[
        ModelWorkerDelegateTaskAction,
        ModelManagerEscalationAction,
        ModelTaskResponseAction,
        ModelTaskQueryAction,
        ModelScheduleMessageAction,
        ModelNoOpAction,
    ],
    Field(discriminator="action_type"),
]


class ModelWorkerTurnDecision(ModelAgentTurnDecision):
    """Ordered runtime action batch for specialists (no credential-form or signup actions)."""

    actions: List[ModelWorkerTurnAction] = Field(  # type: ignore[assignment]
        min_length=1,
        description="Ordered actions run sequentially.",
    )


class FireworksModelTaskPayload(_ModelTurnSchemaBase):
    """Task payload."""

    model_config = ConfigDict(extra="forbid")

    problem_statement: Optional[str] = Field(
        default=None,
        description="Required for delegate_task and manager_escalation: task instructions.",
    )
    answer: Optional[str] = Field(
        default=None,
        description="Required for task_response: user-visible answer.",
    )
    errors: Optional[List[str]] = Field(default=None, description="Errors.")
    task_plan: Optional[str] = Field(default=None, description="Plan summary.")
    thoughts_info: Optional[str] = Field(default=None, description="Task notes.")


class FireworksModelTaskQueryPayload(_ModelTurnSchemaBase):
    """TaskQuery payload."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query_type: Literal["request", "response"] = Field(description="`request` or `response`.")
    message: str = Field(description="Non-empty query or response text.")
    query_reason: Optional[TaskQueryReason] = Field(default=None, description="Query reason.")
    allowed_decisions: Optional[List[TaskQueryDecision]] = Field(
        default=None,
        description="Allowed pause decisions.",
    )
    recoverable_pause_trigger: Optional[RecoverablePauseTrigger] = Field(
        default=None,
        description="Recoverable pause trigger.",
    )
    choice_mode: Optional[Literal["single", "multiple"]] = Field(
        default=None,
        description="Choice mode.",
    )
    choices: Optional[List[TaskQueryChoiceOption]] = Field(
        default=None,
        description="Choice options.",
    )
    allow_free_text: Optional[bool] = Field(
        default=None,
        description="Allow free-text replies with choices.",
    )
    selected_choice_ids: Optional[List[str]] = Field(
        default=None,
        description="Selected option ids (for responses).",
    )

    @model_validator(mode="after")
    def validate_message(self) -> "FireworksModelTaskQueryPayload":
        if not self.message:
            raise ValueError("task_query.message must be non-empty.")
        return self


class CompatibleModelTaskPayload(FireworksModelTaskPayload):
    """Task payload."""


class CompatibleModelTaskQueryPayload(FireworksModelTaskQueryPayload):
    """TaskQuery payload."""


CompatibleTurnActionType = Literal[
    "delegate_task",
    "manager_escalation",
    "task_response",
    "task_query",
    "schedule_message",
    "secure_credential_collection_request",
    "signup_automation_request",
    "noop",
]


# Fireworks rejects `oneOf` and also rejects schema properties that lose their
# `type` during Strands' schema flattening. This wrapper keeps the provider
# schema simple, then validates the returned payload through
# `ModelAgentTurnDecision` before the runtime executes anything.
class FireworksModelTurnAction(_ModelTurnSchemaBase):
    """One runtime action."""

    model_config = ConfigDict(extra="forbid")

    action_type: CompatibleTurnActionType = Field(description="Action type.")
    task: Optional[FireworksModelTaskPayload] = Field(default=None, description="Task request or response payload.")
    target_named_agent_type: Optional[str] = Field(default=None, description="Target specialist type.")
    target_agent_name: Optional[str] = Field(default=None, description="Specific target agent name.")
    check_back_after_minutes: Optional[float] = Field(
        default=None,
        description="Minutes before waking to check unfinished delegated tasks; omit to wait until all end or one fails.",
    )
    manager_escalation: SkipJsonSchema[Optional[Dict[str, Any]]] = Field(
        default=None, description="Worker escalation metadata for TeamArchitect."
    )
    escalation: Optional[Dict[str, Any]] = Field(default=None, description="Escalation metadata.")
    suppress_outbound_dispatch: Optional[bool] = Field(
        default=None,
        description="True only for silent top-level timer/scheduled checks.",
    )
    after_action_report: Optional[Dict[str, Any]] = Field(default=None, description="Advisory follow-up report.")
    task_query: Optional[FireworksModelTaskQueryPayload] = Field(
        default=None,
        description=_COMPATIBLE_TASK_QUERY_DESCRIPTION,
    )
    scheduled_message: Optional[Dict[str, Any]] = Field(default=None, description="New schedule payload.")
    secure_credential_collection_request: Optional[SecureCredentialCollectionRequest] = Field(
        default=None,
        description=_SECURE_CREDENTIAL_COLLECTION_REQUEST_DESCRIPTION,
    )
    signup_automation_request: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Approved signup automation request.",
    )
    reason: Optional[str] = Field(default=None, description="Reason for noop only.")
    attachment_ids: Optional[List[str]] = Field(
        default=None,
        description=DELEGATION_ATTACHMENT_IDS_DESCRIPTION + " Only for delegate_task.",
    )

    @model_validator(mode="after")
    def validate_action_payload(self) -> "FireworksModelTurnAction":
        if self.attachment_ids is not None and self.action_type != "delegate_task":
            raise ValueError("attachment_ids may only be set when action_type is delegate_task.")
        required_payload_fields_by_action_type = {
            "delegate_task": ("task",),
            "manager_escalation": ("task", "escalation"),
            "task_response": ("task",),
            "task_query": ("task_query",),
            "schedule_message": ("scheduled_message",),
            "secure_credential_collection_request": ("secure_credential_collection_request",),
            "signup_automation_request": ("signup_automation_request",),
        }
        required_fields = required_payload_fields_by_action_type.get(self.action_type)
        if required_fields is None:
            return self

        missing_fields = [field_name for field_name in required_fields if getattr(self, field_name) is None]
        if missing_fields:
            raise ValueError(
                f"{', '.join(missing_fields)} required when action_type is {self.action_type}."
            )
        if self.reason is not None and self.action_type != "noop":
            raise ValueError("reason may only be set when action_type is noop.")
        return self


# Keeps action selection as a simple required string instead of exposing a
# discriminated union to providers that reject or follow that schema poorly.
# Runtime validation still passes through the canonical `ModelAgentTurnDecision`.
class CompatibleModelTurnAction(FireworksModelTurnAction):
    """One runtime action."""

    task: Optional[CompatibleModelTaskPayload] = Field(default=None, description="Task request or response payload.")
    task_query: Optional[CompatibleModelTaskQueryPayload] = Field(
        default=None,
        description=_COMPATIBLE_TASK_QUERY_DESCRIPTION,
    )


# Fireworks-compatible wrapper for `ModelAgentTurnDecision`. Not a relaxed
# transport contract: only avoids provider-unsupported JSON Schema constructs;
# the returned object is immediately validated through the canonical model.
class FireworksModelAgentTurnDecision(_ModelTurnSchemaBase):
    """Ordered runtime action batch."""

    _canonical_decision_model: ClassVar[type[ModelAgentTurnDecision]] = (
        ModelAgentTurnDecision
    )

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=_require_agent_turn_decision_selector,
    )

    selected_message_type: str = Field(
        default="AgentTurnDecision",
        description="Always `AgentTurnDecision`.",
    )
    actions: List[FireworksModelTurnAction] = Field(
        description="Ordered actions run sequentially.",
    )
    summary_for_history: Optional[str] = Field(
        default=None,
        description=_SUMMARY_FOR_HISTORY_DESCRIPTION,
    )

    @model_validator(mode="after")
    def validate_fireworks_wrapper(self) -> "FireworksModelAgentTurnDecision":
        if self.selected_message_type != "AgentTurnDecision":
            raise ValueError("selected_message_type must be AgentTurnDecision.")
        if not self.actions:
            raise ValueError("actions must contain at least one action.")
        try:
            self._canonical_decision_model.model_validate(
                self.model_dump(exclude_none=True)
            )
        except ValidationError as exc:
            raise ValueError(
                f"Action batch does not satisfy the canonical {self._canonical_decision_model.__name__} contract: "
                f"{exc}"
            ) from exc
        return self

    def to_model_agent_turn_decision(self) -> ModelAgentTurnDecision:
        return self._canonical_decision_model.model_validate(
            self.model_dump(exclude_none=True)
        )

    def to_runtime_decision(self) -> "StructuredAgentTurnDecision":
        return self.to_model_agent_turn_decision().to_runtime_decision()


# Provider-compatible wrapper for `ModelAgentTurnDecision` for OpenAI-compatible
# routes that follow flat action schemas better than discriminated unions.
class CompatibleModelAgentTurnDecision(FireworksModelAgentTurnDecision):
    """Ordered runtime action batch."""

    actions: List[CompatibleModelTurnAction] = Field(
        description="Ordered actions run sequentially.",
    )


CompatibleWorkerTurnActionType = Literal[
    "delegate_task",
    "manager_escalation",
    "task_response",
    "task_query",
    "schedule_message",
    "noop",
]


# Keeps manager_escalation visible for specialists that attach explicit
# attachment_ids when escalating via delegate_task, while hiding the two
# TeamLead-only credential/signup fields (kept as SkipJsonSchema[None] because
# the parent's validator reads them).
class CompatibleWorkerTurnAction(CompatibleModelTurnAction):
    """One runtime action for specialists."""

    action_type: CompatibleWorkerTurnActionType = Field(  # type: ignore[assignment]
        description="Action type."
    )
    manager_escalation: Optional[Dict[str, Any]] = Field(
        default=None, description="Worker escalation metadata for TeamArchitect."
    )
    secure_credential_collection_request: SkipJsonSchema[None] = None  # type: ignore[assignment]
    signup_automation_request: SkipJsonSchema[None] = None  # type: ignore[assignment]


class CompatibleWorkerTurnDecision(CompatibleModelAgentTurnDecision):
    """Ordered runtime action batch for specialists."""

    _canonical_decision_model: ClassVar[type[ModelAgentTurnDecision]] = (
        ModelWorkerTurnDecision
    )

    actions: List[CompatibleWorkerTurnAction] = Field(  # type: ignore[assignment]
        description="Ordered actions run sequentially.",
    )


class DelegateTaskAction(BaseModel):
    """Runtime action for delegated Task requests."""

    action_type: Literal["delegate_task"] = "delegate_task"
    task: StructuredTaskPayload = Field(description="Task request payload to delegate.")
    target_named_agent_type: Optional[str] = Field(default=None, description="Named specialist queue to receive the task.")
    target_agent_name: Optional[str] = Field(default=None, description="Specific agent name to receive the task.")
    requester_type: Optional[RequesterType] = Field(default=None, description="Optional requester type override.")
    check_back_after_minutes: Optional[float] = Field(
        default=None,
        ge=1,
        le=10080,
        description="Optional. Minutes after which you want to look at this request's delegated tasks again even if not all are done (for example to answer with partial results or stop slow ones). Without it you are woken when every delegated task has ended, or earlier if one fails after automatic retries.",
    )
    manager_escalation: Optional[ManagerEscalationContext] = Field(
        default=None,
        description="Optional worker-origin metadata for manager-mediated escalations.",
    )
    attachment_ids: Optional[List[str]] = Field(
        default=None,
        description=DELEGATION_ATTACHMENT_IDS_DESCRIPTION,
    )

    @model_validator(mode="after")
    def validate_delegate_task(self) -> "DelegateTaskAction":
        if self.task.task_type != MessageMetaType.REQUEST:
            raise ValueError("delegate_task requires task.task_type='request'.")
        if self.manager_escalation is not None and not self.target_named_agent_type and not self.target_agent_name:
            self.target_named_agent_type = TEAM_ARCHITECT_AGENT_TYPE
        return self


class TaskResponseAction(BaseModel):
    """Runtime action for a terminal Task response."""

    action_type: Literal["task_response"] = "task_response"
    task: StructuredTaskPayload = Field(description="Task response payload.")
    suppress_outbound_dispatch: bool = Field(
        default=False,
        description=(
            "True only for top-level timer-origin task responses that should complete locally "
            "without publishing a user-visible reply. Invalid use is repaired by clearing the "
            "flag and dispatching the response normally."
        ),
    )
    after_action_report: Optional[AfterActionReport] = None

    @model_validator(mode="after")
    def validate_task_response(self) -> "TaskResponseAction":
        if self.task.task_type != MessageMetaType.RESPONSE:
            raise ValueError("task_response requires task.task_type='response'.")
        return self


class TaskQueryAction(BaseModel):
    """Runtime action for TaskQuery traffic."""

    action_type: Literal["task_query"] = "task_query"
    task_query: TaskQuery


class ScheduleMessageAction(BaseModel):
    """Runtime action that creates the schedule it describes; a stored schedule is never changed."""

    action_type: Literal["schedule_message"] = "schedule_message"
    scheduled_message: StructuredScheduledMessagePayload


class SendMessageAction(BaseModel):
    """Runtime action for non-task protocol messages."""

    action_type: Literal["send_message"] = "send_message"
    message: StructuredLLMResponse

    @model_validator(mode="after")
    def validate_not_task_request(self) -> "SendMessageAction":
        comms_message = self.message.to_comms_message()
        payload = comms_message.msg_content
        if isinstance(payload, Task) and payload.task_type == MessageMetaType.REQUEST:
            raise ValueError("Task requests must use delegate_task, not send_message.")
        return self


class SecureCredentialCollectionAction(BaseModel):
    """Runtime action for gateway-assisted credential collection or deletion forms."""

    action_type: Literal["secure_credential_collection_request"] = "secure_credential_collection_request"
    secure_credential_collection_request: SecureCredentialCollectionRequest = Field(
        description=(
            "Secure credential request to send to the gateway. The gateway creates the broker form URL; "
            "do not wrap this in send_message. Use flow='credential_deletion' for deletion confirmation. "
            "Set `expires_at` (UTC) to pre-fill automatic deletion for temporary credentials."
        )
    )


class SignupAutomationAction(BaseModel):
    """Runtime action for approved signup automation or manual fallback."""

    action_type: Literal["signup_automation_request"] = "signup_automation_request"
    signup_automation_request: SignupAutomationRequest


class NoOpAction(BaseModel):
    """Runtime action that records that no outbound effect is required."""

    action_type: Literal["noop"] = "noop"
    reason: str = Field(default="No runtime action requested.")


TurnAction = Annotated[
    Union[
        DelegateTaskAction,
        TaskResponseAction,
        TaskQueryAction,
        ScheduleMessageAction,
        SecureCredentialCollectionAction,
        SignupAutomationAction,
        SendMessageAction,
        NoOpAction,
    ],
    Field(discriminator="action_type"),
]


class StructuredAgentTurnDecision(BaseModel):
    """Structured-output contract for one ordered runtime action batch."""

    selected_message_type: Literal["AgentTurnDecision"] = Field(
        default="AgentTurnDecision",
        description="Always `AgentTurnDecision` for the runtime action outbox contract.",
    )
    actions: List[TurnAction] = Field(
        min_length=1,
        description="Ordered runtime actions. Each action completes before the next action begins.",
    )
    summary_for_history: Optional[str] = Field(
        default=None,
        description="Optional concise runtime-visible summary of why these actions were selected.",
    )

    @model_validator(mode="after")
    def validate_action_order(self) -> "StructuredAgentTurnDecision":
        _validate_action_batch_end(self.actions)
        terminal_response_indexes = [
            index for index, action in enumerate(self.actions)
            if isinstance(action, TaskResponseAction)
        ]
        if terminal_response_indexes and terminal_response_indexes[-1] != len(self.actions) - 1:
            raise ValueError("task_response must be the final action in the ordered batch.")
        if len(terminal_response_indexes) > 1:
            raise ValueError("Only one task_response action is allowed in a batch.")
        return self
