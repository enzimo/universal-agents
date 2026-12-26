"""Golden v0.10.0 execution_digest parity and structured execution-change diff tests.

Golden payloads and pinned SHA-256 digests were captured by executing the real
``v0.10.0`` tag code (``git archive v0.10.0``) against its ``execution_digest``
function (now at ``access_control.schedule_execution_identity.execution_digest``):

- ``V0_10_0_DEFAULT_SCHEDULE_JSON`` / ``V0_10_0_DEFAULT_DIGEST``: default-constructed
  ``Task`` without newer fields (``knowledge_view``, ``referenced_conversations``,
  ``worker_handoff_packet``).
- ``V0_10_0_RICH_SCHEDULE_JSON`` / ``V0_10_0_RICH_DIGEST``: ``Task`` carrying nested
  ``UserTaskAttachment`` (with ``AttachmentStorageRef``), ``RepliedMessage``,
  ``GatewayContext`` delivery fields, and ``MessageHeader.response_routing_key`` so
  future non-None default fields on nested models also fail CI immediately.
"""

from __future__ import annotations

import json
import logging

import pytest

from access_control.schedule_execution_identity import (
    bound_execution_inspection_payload,
    build_execution_record,
    execution_changes,
    execution_digest,
    pr411_empty_referenced_conversations_digest,
)
from custom_messages.contracts.attachments_v1 import AttachmentStorageRef, UserTaskAttachment
from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import (
    EXECUTION_JSON_MAX_CHARS,
    EXECUTION_TEXT_PREVIEW_LIMIT,
    ScheduleWorkerBindingV1,
    ScheduleWorkerPolicySpecV1,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass
from tests.test_message_contract import body_schema_file, validator

V0_10_0_DEFINITION_DIGEST = "d" * 64

# Captured directly from tag v0.10.0 (see module docstring).
V0_10_0_DEFAULT_DIGEST = "bbc61d4dc05c6e35a5803fe5e9f8115f816002e8bf78096299741b4243ebd300"
V0_10_0_DEFAULT_SCHEDULE_JSON = (
    '{"schedule_id":"sched_v010_default","message_class":"ScheduledMessage",'
    '"schedule_name":"Daily summary","management_class":"user","system_schedule_kind":null,'
    '"objective_id":null,"claim_team_id":"team_alpha","claim_named_agent_type":"WebResearchAgent",'
    '"claim_agent_id":null,"action_type":"task","fixed_message_text":null,'
    '"fixed_message_attachments":null,"fixed_message_edge_id":null,"install_mode":"replace",'
    '"payload":{"message_class":"Task","task_id":"task_id_010000000001","parent_task_id":null,'
    '"task_state":[],"task_type":"request","problem_statement":"Summarize the daily research notes.",'
    '"errors":null,"task_plan":null,"execution_digest":null,"execution_history":[],'
    '"attachments":[],"replied_message":null,"thoughts_info":null,"answer":null,"failure":null},'
    '"payload_header":{"message_class":"MessageHeader","from_agent_id":null,'
    '"to_routing_path":null,"response_routing_key":"team_alpha_gw_user_gateway",'
    '"timestamp":"2026-10-01T08:00:00+00:00","message_id":"msg_v010_default",'
    '"agent_signature":null,"outbox_action_id":null,"idempotency_key":null,"stored_at":null},'
    '"payload_meta":{"message_class":"MessageMeta","from_agent_name":null,"to_agent_name":null,'
    '"to_named_agent_type":null,"requester_type":null,"is_response_requested":false,'
    '"msg_correlation_id":null,"conversation_id":null,"followup_to_task_id":null,'
    '"objective_id":null,"objective_work_session_id":null,"request_timezone":null,'
    '"gateway_context":{"message_class":"GatewayContext","gateway_instance_name":"home-gw",'
    '"delivery_ref":"dr_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",'
    '"canonical_user_id":"usr_alice","delivery_mode":"scheduled","scheduled_job_id":null,'
    '"schedule_owner_agent_id":null,"heartbeat_source_id":null,"original_message_id":null,'
    '"task_context":null,"schedule_run":null,"parallel_thread":false},'
    '"manager_escalation":null,"redispatch_notice":null,"root_request_blob_ref":null,'
    '"root_request_context_text":null,"decisions_ahead":null},"interval_ms":null,'
    '"cron_expression":"0 9 * * *","cron_timezone":"UTC","repeat_count":null,'
    '"next_fire_at":"2026-10-02T09:00:00+00:00","timing_revision":0,"paused_until":null,'
    '"expires_at_utc":null,"schedule_memory":null,"created_at":"2026-10-01T08:00:00+00:00",'
    '"enabled":true}'
)

# Captured directly from tag v0.10.0 with nested UserTaskAttachment + RepliedMessage + delivery.
V0_10_0_RICH_DIGEST = "576047bb09d2b39c00920a6678c59497ceaadb836bd67be8ab424151aa88cd26"
V0_10_0_RICH_SCHEDULE_JSON = (
    '{"schedule_id":"sched_v010_rich","message_class":"ScheduledMessage",'
    '"schedule_name":"Weekly report with context","management_class":"user",'
    '"system_schedule_kind":null,"objective_id":null,"claim_team_id":"team_alpha",'
    '"claim_named_agent_type":"PersonalAdminAgent","claim_agent_id":"agent_exact_1",'
    '"action_type":"task","fixed_message_text":null,"fixed_message_attachments":null,'
    '"fixed_message_edge_id":null,"install_mode":"replace",'
    '"payload":{"message_class":"Task","task_id":"task_id_010000000002","parent_task_id":null,'
    '"task_state":[],"task_type":"request","problem_statement":"Review the attached report and reply.",'
    '"errors":null,"task_plan":null,"execution_digest":null,"execution_history":[],'
    '"attachments":[{"attachment_id":"att_v010_1","filename":"report.pdf",'
    '"content_type":"application/pdf","kind":"document","size_bytes":2048,'
    '"sha256":"1111111111111111111111111111111111111111111111111111111111111111",'
    '"created_at":"2026-10-01T08:00:00+00:00","origin":"web_chat",'
    '"storage_refs":[{"storage_type":"blob",'
    '"sha256":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA","size":2048,'
    '"media_type":"application/pdf","name":"report.pdf"}],"caption":"Q3 report"}],'
    '"replied_message":{"author":"assistant","author_name":null,'
    '"text":"Previous weekly summary","shortened":false,"quoted_text":null,'
    '"sent_at":"2026-09-30T09:00:00.000Z"},"thoughts_info":null,"answer":null,"failure":null},'
    '"payload_header":{"message_class":"MessageHeader","from_agent_id":null,'
    '"to_routing_path":null,"response_routing_key":"team_alpha_gw_user_gateway",'
    '"timestamp":"2026-10-01T08:00:00+00:00","message_id":"msg_v010_rich",'
    '"agent_signature":null,"outbox_action_id":null,"idempotency_key":null,"stored_at":null},'
    '"payload_meta":{"message_class":"MessageMeta","from_agent_name":null,"to_agent_name":null,'
    '"to_named_agent_type":null,"requester_type":null,"is_response_requested":false,'
    '"msg_correlation_id":null,"conversation_id":null,"followup_to_task_id":null,'
    '"objective_id":null,"objective_work_session_id":null,"request_timezone":null,'
    '"gateway_context":{"message_class":"GatewayContext","gateway_instance_name":"home-gw",'
    '"delivery_ref":"dr_BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB",'
    '"canonical_user_id":"usr_alice","delivery_mode":"proactive","scheduled_job_id":null,'
    '"schedule_owner_agent_id":null,"heartbeat_source_id":null,"original_message_id":null,'
    '"task_context":null,"schedule_run":null,"parallel_thread":false},'
    '"manager_escalation":null,"redispatch_notice":null,"root_request_blob_ref":null,'
    '"root_request_context_text":null,"decisions_ahead":null},"interval_ms":86400000,'
    '"cron_expression":null,"cron_timezone":null,"repeat_count":null,'
    '"next_fire_at":"2026-10-02T09:00:00+00:00","timing_revision":0,"paused_until":null,'
    '"expires_at_utc":null,"schedule_memory":null,"created_at":"2026-10-01T08:00:00+00:00",'
    '"enabled":true}'
)


def _binding_for(
    schedule: ScheduledMessage,
    *,
    definition_digest: str = V0_10_0_DEFINITION_DIGEST,
    digest_override: str | None = None,
) -> ScheduleWorkerBindingV1:
    owner = schedule.payload_meta.gateway_context.canonical_user_id
    return ScheduleWorkerBindingV1(
        schedule_id=schedule.schedule_id,
        team_id=schedule.claim_team_id,
        owner_canonical_user_id=owner,
        target_agent_type=schedule.claim_named_agent_type,
        definition_digest=definition_digest,
        execution_digest=digest_override
        or execution_digest(schedule, definition_digest),
        revision=1,
        policy=ScheduleWorkerPolicySpecV1(),
        actor_principal_id="lead",
        authority_mode="agreement",
    )


def test_v0100_default_and_rich_legacy_payloads_match_pinned_digests() -> None:
    default_schedule = ScheduledMessage.model_validate_json(V0_10_0_DEFAULT_SCHEDULE_JSON)
    assert default_schedule.payload.referenced_conversations == []
    assert execution_digest(default_schedule, V0_10_0_DEFINITION_DIGEST) == V0_10_0_DEFAULT_DIGEST

    rich_schedule = ScheduledMessage.model_validate_json(V0_10_0_RICH_SCHEDULE_JSON)
    assert rich_schedule.payload.referenced_conversations == []
    assert execution_digest(rich_schedule, V0_10_0_DEFINITION_DIGEST) == V0_10_0_RICH_DIGEST


def test_default_constructed_current_task_matches_pinned_v0100_digests() -> None:
    constructed_default = ScheduledMessage(
        schedule_id="sched_v010_default",
        schedule_name="Daily summary",
        management_class=ScheduleManagementClass.USER,
        claim_team_id="team_alpha",
        claim_named_agent_type="WebResearchAgent",
        payload=Task(
            task_id="task_id_010000000001",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Summarize the daily research notes.",
        ),
        payload_header=MessageHeader(
            message_id="msg_v010_default",
            timestamp="2026-10-01T08:00:00+00:00",
            response_routing_key="team_alpha_gw_user_gateway",
        ),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                gateway_instance_name="home-gw",
                delivery_ref="dr_" + "A" * 43,
                delivery_mode="scheduled",
            )
        ),
        cron_expression="0 9 * * *",
        cron_timezone="UTC",
        repeat_count=None,
        next_fire_at="2026-10-02T09:00:00+00:00",
        created_at="2026-10-01T08:00:00+00:00",
    )
    assert execution_digest(constructed_default, V0_10_0_DEFINITION_DIGEST) == V0_10_0_DEFAULT_DIGEST

    constructed_rich = ScheduledMessage(
        schedule_id="sched_v010_rich",
        schedule_name="Weekly report with context",
        management_class=ScheduleManagementClass.USER,
        claim_team_id="team_alpha",
        claim_named_agent_type="PersonalAdminAgent",
        claim_agent_id="agent_exact_1",
        payload=Task(
            task_id="task_id_010000000002",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Review the attached report and reply.",
            attachments=[
                UserTaskAttachment(
                    attachment_id="att_v010_1",
                    filename="report.pdf",
                    content_type="application/pdf",
                    kind="document",
                    size_bytes=2048,
                    sha256="1" * 64,
                    created_at="2026-10-01T08:00:00+00:00",
                    origin="web_chat",
                    storage_refs=[
                        AttachmentStorageRef(
                            storage_type="blob",
                            sha256="A" * 43,
                            size=2048,
                            media_type="application/pdf",
                            name="report.pdf",
                        )
                    ],
                    caption="Q3 report",
                )
            ],
            replied_message=RepliedMessage(
                author="assistant",
                text="Previous weekly summary",
                shortened=False,
                sent_at="2026-09-30T09:00:00.000Z",
            ),
        ),
        payload_header=MessageHeader(
            message_id="msg_v010_rich",
            timestamp="2026-10-01T08:00:00+00:00",
            response_routing_key="team_alpha_gw_user_gateway",
        ),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                gateway_instance_name="home-gw",
                delivery_ref="dr_" + "B" * 43,
                delivery_mode="proactive",
            )
        ),
        interval_ms=86_400_000,
        repeat_count=None,
        next_fire_at="2026-10-02T09:00:00+00:00",
        created_at="2026-10-01T08:00:00+00:00",
    )
    assert execution_digest(constructed_rich, V0_10_0_DEFINITION_DIGEST) == V0_10_0_RICH_DIGEST


def test_new_non_none_task_default_field_breaks_golden_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    schedule = ScheduledMessage.model_validate_json(V0_10_0_DEFAULT_SCHEDULE_JSON)
    original_dump = Task.model_dump

    def dump_with_future_default(self: Task, *args, **kwargs):
        dumped = original_dump(self, *args, **kwargs)
        dumped["future_non_none_default"] = []
        return dumped

    monkeypatch.setattr(Task, "model_dump", dump_with_future_default)
    assert execution_digest(schedule, V0_10_0_DEFINITION_DIGEST) != V0_10_0_DEFAULT_DIGEST


# Captured from this change (v0.10.0 had no referenced_conversations field) to
# guard against future non-None default fields on ConversationReferenceV1.
DEFAULT_WITH_ONE_REF_DIGEST = (
    "ff6a3f2a14555f5e54601be75188bc0f4f06e47d5631c397bc8ec6d0b83cdd6d"
)


def test_non_empty_referenced_conversations_changes_execution_digest() -> None:
    schedule = ScheduledMessage.model_validate_json(V0_10_0_DEFAULT_SCHEDULE_JSON)
    base = execution_digest(schedule, V0_10_0_DEFINITION_DIGEST)
    assert base == V0_10_0_DEFAULT_DIGEST
    # PR #411 helper matches the exact empty-list digest and differs from canonical v0.10.0.
    pr411 = pr411_empty_referenced_conversations_digest(schedule, V0_10_0_DEFINITION_DIGEST)
    assert pr411 is not None and pr411 != base

    with_one = schedule.model_copy(deep=True)
    with_one.payload.referenced_conversations = [
        ConversationReferenceV1(conversation_id="conv_prior_1")
    ]
    one_digest = execution_digest(with_one, V0_10_0_DEFINITION_DIGEST)
    assert one_digest == DEFAULT_WITH_ONE_REF_DIGEST
    assert one_digest != base
    # C09: PR #411 helper returns None once referenced_conversations is non-empty.
    assert pr411_empty_referenced_conversations_digest(with_one, V0_10_0_DEFINITION_DIGEST) is None

    with_two = schedule.model_copy(deep=True)
    with_two.payload.referenced_conversations = [
        ConversationReferenceV1(conversation_id="conv_prior_2")
    ]
    two_digest = execution_digest(with_two, V0_10_0_DEFINITION_DIGEST)
    assert two_digest != base
    assert two_digest != one_digest


def test_execution_changes_reports_each_field_and_guarantees_non_empty_changed_fields() -> None:
    base = ScheduledMessage.model_validate_json(V0_10_0_DEFAULT_SCHEDULE_JSON)
    binding = _binding_for(base)
    record = build_execution_record(
        base,
        schedule_id=base.schedule_id,
        team_id=base.claim_team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )

    # Unchanged schedule: no review needed and no task text duplicated.
    unchanged = execution_changes(binding, record, base)
    assert not unchanged.requires_review
    assert unchanged.saved_record_available
    assert unchanged.changed_fields == ()
    assert unchanged.problem_statement_before is None
    assert unchanged.problem_statement_after is None

    # Mutate task/problem_statement, referenced_conversations, team, type, agent, delivery, route.
    edited = base.model_copy(deep=True)
    edited.payload.problem_statement = "Send the summary externally."
    edited.payload.referenced_conversations = [
        ConversationReferenceV1(conversation_id="conv_99")
    ]
    edited.claim_team_id = "team_beta"
    edited.claim_named_agent_type = "PersonalAdminAgent"
    edited.claim_agent_id = "agent_pinned"
    edited.payload_meta.gateway_context.delivery_mode = "proactive"
    edited.payload_header.response_routing_key = "team_beta_gw_user_gateway"

    diff = execution_changes(binding, record, edited)
    assert diff.requires_review is True
    assert diff.saved_record_available is True
    assert diff.owner_changed is False
    assert diff.changed_fields == (
        "task",
        "team",
        "type",
        "agent",
        "delivery",
        "response_route",
    )
    assert diff.task_changed is True
    assert set(diff.task_fields_changed) == {"problem_statement", "referenced_conversations"}
    assert diff.problem_statement_changed is True
    assert diff.problem_statement_before == "Summarize the daily research notes."
    assert diff.problem_statement_after == "Send the summary externally."
    assert diff.team_before == "team_alpha" and diff.team_after == "team_beta"
    assert diff.type_before == "WebResearchAgent" and diff.type_after == "PersonalAdminAgent"
    assert diff.agent_before is None and diff.agent_after == "agent_pinned"
    assert diff.delivery_before["delivery_mode"] == "scheduled"
    assert diff.delivery_after["delivery_mode"] == "proactive"
    assert diff.response_route_before == "team_alpha_gw_user_gateway"
    assert diff.response_route_after == "team_beta_gw_user_gateway"


def test_execution_changes_withholds_prior_owner_details_when_owner_changed() -> None:
    base = ScheduledMessage.model_validate_json(V0_10_0_DEFAULT_SCHEDULE_JSON)
    binding = _binding_for(base)
    record = build_execution_record(
        base,
        schedule_id=base.schedule_id,
        team_id=base.claim_team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )
    # C10: mutate owner, task text, and agent type together with a matching saved record.
    reassigned = base.model_copy(deep=True)
    reassigned.payload_meta.gateway_context.canonical_user_id = "usr_bob"
    reassigned.payload.problem_statement = "Bob's new instructions."
    reassigned.claim_named_agent_type = "PersonalAdminAgent"

    diff = execution_changes(binding, record, reassigned)
    assert diff.requires_review is True
    assert diff.owner_changed is True
    assert diff.saved_record_available is True
    assert diff.changed_fields == ("task", "owner", "type")
    assert diff.task_changed is True
    assert diff.task_fields_changed == ("problem_statement",)
    assert diff.problem_statement_changed is True
    assert diff.type_before == "WebResearchAgent"
    assert diff.type_after == "PersonalAdminAgent"
    # Prior-owner private values are withheld.
    assert diff.owner_before is None
    assert diff.owner_after == "usr_bob"
    assert diff.problem_statement_before is None
    assert diff.problem_statement_length_before is None
    assert diff.problem_statement_after == "Bob's new instructions."
    assert diff.delivery_before is None
    assert diff.delivery_after["delivery_ref"] == "dr_" + "A" * 43
    assert diff.response_route_before is None

    # C10 safeguard: withhold_prior_owner on an unchanged schedule keeps requires_review=False.
    unchanged_withheld = execution_changes(binding, record, base, withhold_prior_owner=True)
    assert unchanged_withheld.requires_review is False
    assert unchanged_withheld.owner_changed is False
    assert unchanged_withheld.owner_before is None
    assert unchanged_withheld.delivery_before is None

    # C10 safeguard: blank binding owner still detects owner change from record.owner.
    blank_owner_binding = binding.model_copy(update={"owner_canonical_user_id": ""})
    blank_diff = execution_changes(blank_owner_binding, record, reassigned)
    assert blank_diff.owner_changed is True
    assert blank_diff.owner_before is None
    assert blank_diff.problem_statement_before is None
    assert blank_diff.delivery_before is None


def test_execution_changes_handles_missing_and_mismatched_saved_records(caplog: pytest.LogCaptureFixture) -> None:
    base = ScheduledMessage.model_validate_json(V0_10_0_DEFAULT_SCHEDULE_JSON)
    binding = _binding_for(base)
    edited = base.model_copy(deep=True)
    edited.payload.problem_statement = "Changed without prior snapshot."

    no_record = execution_changes(binding, None, edited)
    assert no_record.requires_review is True
    assert no_record.saved_record_available is False
    assert no_record.problem_statement_before is None
    assert no_record.problem_statement_after == "Changed without prior snapshot."
    assert no_record.owner_after == "usr_alice"

    stale_record = build_execution_record(
        edited,
        schedule_id=edited.schedule_id,
        team_id=edited.claim_team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )
    with caplog.at_level(logging.WARNING):
        mismatched = execution_changes(binding, stale_record, edited)
    assert mismatched.requires_review is True
    assert mismatched.saved_record_available is False
    assert "event=schedule_worker_execution_record_digest_mismatch" in caplog.text


def test_execution_changes_detects_edit_beyond_preview_limit() -> None:
    base = ScheduledMessage.model_validate_json(V0_10_0_DEFAULT_SCHEDULE_JSON)
    prefix = "A" * (EXECUTION_TEXT_PREVIEW_LIMIT + 200)
    base.payload.problem_statement = prefix + "old-ending"
    binding = _binding_for(base)
    record = build_execution_record(
        base,
        schedule_id=base.schedule_id,
        team_id=base.claim_team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )

    edited = base.model_copy(deep=True)
    edited.payload.problem_statement = prefix + "new-ending-longer"
    diff = execution_changes(binding, record, edited)
    assert diff.requires_review is True
    assert diff.problem_statement_changed is True
    assert diff.problem_statement_diff_beyond_preview is True
    assert diff.problem_statement_length_before == len(prefix + "old-ending")
    assert diff.problem_statement_length_after == len(prefix + "new-ending-longer")
    assert "more characters not shown" in (diff.problem_statement_before or "")
    assert "more characters not shown" in (diff.problem_statement_after or "")


@pytest.mark.parametrize(
    ("label", "before_char", "after_char"),
    [
        ("ascii", "a", "b"),
        ("quotes_newlines", '"\n', "\\\n"),
        ("cyrillic", "Ж", "Я"),
        ("emoji", "🚀", "🔥"),
    ],
)
def test_bounded_execution_inspection_fits_wire_limit_for_escaped_and_multibyte_text(
    label: str, before_char: str, after_char: str
) -> None:
    base = ScheduledMessage.model_validate_json(V0_10_0_DEFAULT_SCHEDULE_JSON)
    base.payload.problem_statement = before_char * (EXECUTION_TEXT_PREVIEW_LIMIT + 500)
    binding = _binding_for(base)
    record = build_execution_record(
        base,
        schedule_id=base.schedule_id,
        team_id=base.claim_team_id,
        policy_revision=binding.revision,
        definition_digest=binding.definition_digest,
    )
    edited = base.model_copy(deep=True)
    edited.payload.problem_statement = after_char * (EXECUTION_TEXT_PREVIEW_LIMIT + 500)

    changes = execution_changes(binding, record, edited)
    raw = {
        "status": "changed",
        "recorded_at_utc": record.recorded_at_utc.isoformat(),
        "changes": changes.model_dump(mode="json"),
    }
    bounded = bound_execution_inspection_payload(
        raw,
        raw_before=record.problem_statement,
        raw_before_length=record.problem_statement_length,
        raw_after=edited.payload.problem_statement,
        raw_after_length=len(edited.payload.problem_statement),
    )
    serialized = json.dumps(bounded)
    assert len(serialized) <= EXECUTION_JSON_MAX_CHARS, f"{label}: {len(serialized)}"
    assert "more characters not shown" in bounded["changes"]["problem_statement_before"]
    assert "more characters not shown" in bounded["changes"]["problem_statement_after"]

    # Validate serialized execution_json against schedules.inspect_worker.reply wire schema.
    validator(body_schema_file("schedules.inspect_worker.reply")).validate(
        {
            "outcome": "ok",
            "schedule_id": base.schedule_id,
            "seen_version": "a" * 64,
            "management_class": "user",
            "worker_configuration_supported": True,
            "policy_revision": 1,
            "automation_enabled": True,
            "schedule_enabled": True,
            "execution_json": serialized,
            "repair_instructions": {"type": "inline", "text": "Confirm the change."},
        }
    )
