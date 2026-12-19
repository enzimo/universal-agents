"""A2 verification: delivery-reference isolation across GatewayContext, agent prompts, stores, and gateway resolution."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
    UnknownDeliveryRefError,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents.instance_delivery_context import (
    default_notification_gateway_context,
    render_delivery_settings_context,
)
from custom_agents.prompt_context_sanitization import (
    render_current_request_context,
    render_incoming_message_summary,
)
from custom_agents.request_prompt_context import build_request_conversation_context
from custom_agents.runtime_configuration_context import _user_communication_payload
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    PERSON_GATEWAY_FIELDS,
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.providers._user_scope import _pinned_memory_context_for_agent
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from team_transfer.schedules import SchedulesSection, _upgrade_schedules_to_v8

FORBIDDEN_CHAT_FIELDS = frozenset({"session_key", "channel_name", "user_id", "chat_id", "thread_id"})
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gateway_context_schema_and_person_fields_have_zero_chat_fields() -> None:
    """GatewayContext and PERSON_GATEWAY_FIELDS carry delivery_ref and delivery_mode, never chat coordinates."""

    assert FORBIDDEN_CHAT_FIELDS.isdisjoint(GatewayContext.model_fields.keys())
    assert FORBIDDEN_CHAT_FIELDS.isdisjoint(PERSON_GATEWAY_FIELDS)
    assert "delivery_ref" in GatewayContext.model_fields
    assert "delivery_mode" in GatewayContext.model_fields
    assert "delivery_ref" in PERSON_GATEWAY_FIELDS

    ctx = GatewayContext(
        delivery_ref="dr_opaque_ref",
        delivery_mode="interactive",
        canonical_user_id="usr_alice",
        session_key="telegram:should_be_ignored",  # type: ignore[call-arg]
        channel_name="telegram",  # type: ignore[call-arg]
        chat_id="-100999",  # type: ignore[call-arg]
        thread_id="42",  # type: ignore[call-arg]
        user_id="tg_1",  # type: ignore[call-arg]
    )
    dumped = ctx.model_dump()
    assert FORBIDDEN_CHAT_FIELDS.isdisjoint(dumped.keys())
    for field_name in FORBIDDEN_CHAT_FIELDS:
        assert not hasattr(ctx, field_name)


def test_production_code_never_passes_chat_fields_to_gateway_context() -> None:
    """AST scan across production packages confirms no GatewayContext(...) call sets removed chat fields."""

    violations: list[str] = []
    for package in ("custom_agents", "custom_tools", "team_services", "assistant_gateway", "custom_messages"):
        pkg_dir = REPO_ROOT / package
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else ""
                )
                if func_name != "GatewayContext":
                    continue
                for kw in node.keywords:
                    if kw.arg in FORBIDDEN_CHAT_FIELDS:
                        rel = py_file.relative_to(REPO_ROOT)
                        violations.append(f"{rel}:{node.lineno} GatewayContext({kw.arg}=...)")
    assert violations == [], f"Production GatewayContext calls still pass chat fields: {violations}"


def test_agent_prompts_and_config_payload_omit_all_chat_fields(tmp_path: Path) -> None:
    """Prompts and runtime config context built for agents expose delivery_mode only, never channel/chat/session."""

    config = GatewayInstanceConfig(instance_name="test-inst", instance_root=str(tmp_path))
    config.user.canonical_user_id = "usr_alice"
    config.user.default_session_key = "secret_session_key_123"
    config.delivery.default_target.channel_name = "telegram"
    config.delivery.default_target.chat_id = "secret_chat_999"
    config.delivery.default_target.thread_id = "secret_thread_77"

    default_ctx = default_notification_gateway_context(config)
    assert FORBIDDEN_CHAT_FIELDS.isdisjoint(default_ctx.model_dump().keys())

    delivery_prompt = render_delivery_settings_context(config.delivery)
    for forbidden_text in (
        "Default delivery channel:",
        "telegram",
        "secret_chat_999",
        "secret_thread_77",
        "secret_session_key_123",
    ):
        assert forbidden_text not in delivery_prompt

    comm_payload = _user_communication_payload(config)
    for forbidden_key in ("preferred_channel", "preferred_chat_id", "preferred_thread_id", "default_session_key"):
        assert forbidden_key not in comm_payload
    assert "secret_" not in str(comm_payload)

    meta = MessageMeta(
        conversation_id="conv_a2_1",
        gateway_context=GatewayContext(
            delivery_ref="dr_opaque_1",
            delivery_mode="interactive",
            canonical_user_id="usr_alice",
        ),
    )
    task = Task(task_type=MessageMetaType.REQUEST, problem_statement="Check status")

    request_ctx = render_current_request_context(task, meta)
    assert "- Delivery mode: interactive" in request_ctx
    assert "- Channel:" not in request_ctx

    summary = render_incoming_message_summary(content=task, header=None, meta=meta)
    assert "delivery_mode=interactive" in summary
    assert "channel=" not in summary

    conv_ctx = build_request_conversation_context(meta, request_text="Check status")
    assert "Current conversation_id: conv_a2_1" in conv_ctx
    assert "session_key" not in conv_ctx


def test_agent_pinned_memory_source_records_zero_chat_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_pinned_memory_context_for_agent populates conversation_id and task_id only, never chat fields."""

    import custom_tools.providers._user_scope as user_scope

    monkeypatch.setattr(
        user_scope,
        "agent_change_writer",
        lambda _agent: SimpleNamespace(kind="person", person_id="usr_alice"),
    )
    meta = MessageMeta(
        conversation_id="conv_pm_1",
        request_timezone="UTC",
        gateway_context=GatewayContext(
            delivery_ref="dr_opaque_pm",
            delivery_mode="interactive",
            canonical_user_id="usr_alice",
        ),
    )
    monkeypatch.setattr(user_scope, "_active_task_context", lambda _agent: ("task_pm_1", meta))
    agent = SimpleNamespace(
        id="agent_1",
        name="TeamArchitect",
        named_agent_type="TeamArchitect",
        team_id="team_test",
    )
    ctx = _pinned_memory_context_for_agent(agent, canonical_user_id="usr_alice")
    assert ctx.source.conversation_id == "conv_pm_1"
    assert ctx.source.task_id == "task_pm_1"
    assert ctx.source.gateway_session_key is None
    assert ctx.source.channel_name is None
    assert ctx.source.chat_id is None
    assert ctx.source.thread_id is None


def test_gateway_projection_resolves_delivery_ref_and_refuses_unknown_ref(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """GatewayDeliveryProjection resolves delivery_ref strictly from gateway sessions and refuses unknown refs."""

    refs = DeliveryRefs("team_test", b"a" * 32)
    alice_session = SimpleNamespace(
        session_key="telegram:alice:101",
        owner_canonical_user_id="usr_alice",
        channel_name="telegram",
        user_id="tg_alice",
        chat_id="101",
        thread_id="7",
    )
    owner_session = SimpleNamespace(
        session_key="cli:owner:default",
        owner_canonical_user_id="usr_owner",
        channel_name="cli",
        user_id="usr_owner",
        chat_id="cli:default",
        thread_id=None,
    )
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="cli:owner:default"),
        sessions=SimpleNamespace(
            get_session=lambda key: {"telegram:alice:101": alice_session, "cli:owner:default": owner_session}.get(key),
            get_session_by_conversation_id=lambda _conv: None,
            list_sessions=lambda limit, owner_canonical_user_id=None: [alice_session]
            if owner_canonical_user_id in (None, "usr_alice")
            else [],
            list_unowned_sessions=lambda limit: [],
        ),
        delivery=SimpleNamespace(
            get_scheduled_target=lambda _sid: None,
            get_scheduled_target_by_conversation_id=lambda _conv_id: None,
            list_scheduled_targets=lambda *, limit=50: [],
        ),
        presentation=SimpleNamespace(message_type=lambda _c: "response", message_level=lambda _c: None),
        attachments=SimpleNamespace(resolve=lambda _c, person_id=None: ()),
        delivery_refs=refs,
        logger=logging.getLogger("test.a2.projection"),
    )

    known_env = MessageEnvelope(
        msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="ok"),
        msg_header=MessageHeader(from_agent_id="lead"),
        msg_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                delivery_ref=refs.ref("telegram:alice:101"),
                delivery_mode="interactive",
            )
        ),
    )
    event = projection.project(envelope=known_env, rendered_text="Hello Alice", request_record=None)
    assert (event.session_key, event.channel_name, event.chat_id, event.thread_id) == (
        "telegram:alice:101",
        "telegram",
        "101",
        "7",
    )

    unknown_env = MessageEnvelope(
        msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="nope"),
        msg_header=MessageHeader(from_agent_id="lead"),
        msg_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="usr_owner",
                delivery_ref="dr_unknown_never_matches",
                delivery_mode="interactive",
            )
        ),
    )
    with caplog.at_level(logging.WARNING, logger="test.a2.projection"):
        with pytest.raises(UnknownDeliveryRefError):
            projection.project(envelope=unknown_env, rendered_text="Should not deliver", request_record=None)
    assert "event=gateway_unknown_delivery_ref" in caplog.text


def test_agent_packages_never_getattr_removed_chat_fields_from_gateway_context() -> None:
    """AST scan confirms custom_agents and custom_tools never getattr removed chat fields from gateway_context (C51)."""

    violations: list[str] = []
    for package in ("custom_agents", "custom_tools"):
        pkg_dir = REPO_ROOT / package
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if not (isinstance(node.func, ast.Name) and node.func.id == "getattr"):
                    continue
                if len(node.args) < 2:
                    continue
                attr_arg = node.args[1]
                if not (isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)):
                    continue
                if attr_arg.value not in FORBIDDEN_CHAT_FIELDS:
                    continue
                target_text = ast.unparse(node.args[0]).lower()
                if "gateway" in target_text or "gw_ctx" in target_text or "active_context" in target_text:
                    rel = py_file.relative_to(REPO_ROOT)
                    violations.append(f"{rel}:{node.lineno} getattr({ast.unparse(node.args[0])}, {attr_arg.value!r})")
    assert violations == [], f"Agent packages still getattr removed chat fields from gateway_context: {violations}"

    context_memory_source = (REPO_ROOT / "custom_tools/providers/context_memory.py").read_text(encoding="utf-8")
    assert "session_key" not in context_memory_source


def test_team_transfer_schedules_v8_strips_legacy_chat_fields() -> None:
    """SchedulesSection v8 conversion strips legacy chat fields and synthesizes missing scheduled_target (C50)."""

    assert SchedulesSection.schema_version >= 8
    legacy_record = {
        "kind": "schedule",
        "record_id": "sched_legacy",
        "schedule": {
            "remaining_count": None,
            "owner_vouched": True,
            "markdown": (
                "# Legacy Schedule\n\n"
                "```yaml\n"
                "schedule_id: sched_legacy\n"
                "payload_meta:\n"
                "  conversation_id: conv_legacy\n"
                "  gateway_context:\n"
                "    canonical_user_id: usr_alice\n"
                "    session_key: telegram:alice:old\n"
                "    channel_name: telegram\n"
                "    user_id: tg_alice\n"
                "    chat_id: '101'\n"
                "    thread_id: '7'\n"
                "    delivery_mode: cron\n"
                "```\n"
            ),
        },
    }
    upgraded_records = _upgrade_schedules_to_v8([legacy_record])
    assert len(upgraded_records) == 2
    upgraded, synthesized = upgraded_records
    md = upgraded["schedule"]["markdown"]
    for forbidden in ("session_key", "channel_name", "user_id: tg_alice", "chat_id", "thread_id"):
        assert forbidden not in md
    assert "delivery_mode: cron" in md
    assert "canonical_user_id: usr_alice" in md
    assert synthesized["kind"] == "scheduled_target"
    assert synthesized["record_id"] == "sched_legacy"
    assert synthesized["target"] == {
        "schedule_id": "sched_legacy",
        "session_key": "telegram:alice:old",
        "conversation_id": "conv_legacy",
        "owner_person_id": "usr_alice",
    }

    # If a scheduled_target already exists for sched_legacy, do not synthesize a duplicate.
    existing_target = {
        "kind": "scheduled_target",
        "record_id": "sched_legacy",
        "target": {
            "schedule_id": "sched_legacy",
            "session_key": "telegram:alice:explicit",
            "conversation_id": "conv_explicit",
            "owner_person_id": "usr_alice",
        },
    }
    with_existing = _upgrade_schedules_to_v8([legacy_record, existing_target])
    targets = [r for r in with_existing if r["kind"] == "scheduled_target"]
    assert len(targets) == 1
    assert targets[0]["target"]["session_key"] == "telegram:alice:explicit"
