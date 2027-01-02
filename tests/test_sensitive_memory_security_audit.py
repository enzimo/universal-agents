"""Targeted security, privacy, isolation, and correctness regression tests for sensitive memory."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import assistant_gateway.interactive_apps.discord as discord_module
from assistant_gateway.interactive_apps.discord import DiscordInteractiveApp as _DiscordInteractiveApp
from custom_agents.context_engine.dream_context import build_dream_topic_map_snapshot
from custom_agents.context_engine.layer2_snapshot import (
    Layer2SnapshotManager,
    _diff_against_effective,
    build_fact_entries,
    build_layer2_snapshot_document,
    render_layer2_snapshot,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.pinned_memory_runtime import public_pinned_memory_fact
from custom_agents.pinned_memory_source import SourceOptions, read_source_memories, resolve_export_source
from custom_agents.pinned_memory_transfer import ExportSelection, ExportedFactV1, build_export
from custom_agents.turn_provenance import is_running_task_tainted
from custom_messages.enums import RequesterType
from custom_tools.providers import _memory_marks
from custom_tools.providers._memory_marks import memory_marks
from custom_tools.providers.memory import memory
from custom_tools.tool_results import result_text
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.change_ledger import ChangeWriter, ChangeWriterKind
from storage.config import resolve_storage_settings
from storage.dream_topic_repository import create_dream_topic_repository
from storage.pinned_memory_changes import MemoryWriter
from storage.pinned_memory_repository import (
    PinnedMemoryInputError,
    create_pinned_memory_repository,
)
from tests.application_test_doubles import (
    application_from as GatewayApplicationFacade,
    interactive_app_runtime_from,
)
from tests.shared_test_doubles import (
    RecordingBridge as _FakeBridge,
    RegisteredUserGateway as _RegisteredUserGatewayBase,
)
from tests.test_access_request_tools import storage as access_storage
from tests.test_dream_topic_repository import (
    ALICE,
    TEAM as DREAM_TEAM,
    _seed_conversation_with_turns,
    _seed_topic_for_test,
)
from tests.test_gateway_signal_app import _make_signal_app
from tests.test_memory_tools import agent, call  # noqa: F401 - shared fixture
from tests.test_strands_user_scope_tools import _signed_task_contexts  # noqa: F401 - signing keys
from ua_kernel.memory_sensitivity import (
    SENSITIVE_MEMORY_RULE,
    PersonChoseMarkError,
    SensitivityMark,
    next_mark,
    shown_as_sensitive,
)

storage = access_storage
PERSON = MemoryWriter("team_a", ChangeWriter(ChangeWriterKind.PERSON, person_id="ann"))
AGENT = MemoryWriter.system("team_a")


def _sqlite(tmp_path: Path):
    return resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "task_history.db")}}
    )


def _mark_of(facts, memory_id: int = 1) -> tuple[str | None, str | None]:
    row = next(r for r in facts.list_usermem(canonical_user_id="ann") if r.memory_id == memory_id)
    return row.sensitivity, row.sensitivity_set_by


def _seed_stored_layer2_epoch(
    conv_store: ConversationStore,
    *,
    team_id: str,
    owner: str,
    conversation_id: str,
    snapshot_doc: dict,
) -> None:
    conv_store.ensure_thread(
        conversation_id=conversation_id,
        team_id=team_id,
        owner_canonical_user_id=owner,
        owner_agent_id="agent_lead",
        owner_agent_name="TeamArchitect",
        requester_name=owner,
        requester_id=owner,
        root_task_id=f"task_{conversation_id}",
        subject_preview="Sensitive test",
    )
    epoch = conv_store.commit_context_epoch(
        conversation_id=conversation_id,
        trigger="initial",
        owner_canonical_user_id=owner,
        base_snapshot_json=snapshot_doc,
        base_snapshot_sha256="seed_sha",
        rebake_required=False,
    )
    assert epoch["base_snapshot_json"] is not None
    assert epoch["rebake_required"] is False


# -- 1. Agent undo sensitivity downgrade bypasses --------------------------------------


def test_agent_undo_cannot_downgrade_sensitive_mark_to_ordinary(tmp_path: Path) -> None:
    facts = create_pinned_memory_repository(_sqlite(tmp_path))
    facts.create_usermem(
        canonical_user_id="ann",
        fact_text="Has diabetes.",
        capacity=10,
        writer=AGENT,
        sensitivity="ordinary",
    )
    marked = facts.replace_usermem(
        canonical_user_id="ann",
        memory_id=1,
        writer=AGENT,
        sensitivity="sensitive",
        sensitivity_set_by="agent",
    )
    assert marked is not None and marked.event_id is not None
    assert _mark_of(facts) == ("sensitive", "agent")

    # An agent (including a tainted one) must never revert a sensitive mark back to ordinary.
    facts.undo_memory_event(marked.event_id, writer=AGENT)
    assert _mark_of(facts) == ("sensitive", "agent")

    # The person themselves can still undo their own or an agent's mark change.
    facts.undo_memory_event(marked.event_id, writer=PERSON)
    assert _mark_of(facts) == ("ordinary", "agent")


def test_agent_undo_cannot_clear_sensitive_mark_for_two_step_downgrade(tmp_path: Path) -> None:
    facts = create_pinned_memory_repository(_sqlite(tmp_path))
    facts.create_usermem(
        canonical_user_id="ann",
        fact_text="Has diabetes.",
        capacity=10,
        writer=AGENT,
    )
    assert _mark_of(facts) == (None, None)
    marked = facts.replace_usermem(
        canonical_user_id="ann",
        memory_id=1,
        writer=AGENT,
        sensitivity="sensitive",
        sensitivity_set_by="agent",
    )
    assert marked is not None and marked.event_id is not None

    # Agent undo must not strip sensitive back to unreviewed (which would then permit marking ordinary).
    facts.undo_memory_event(marked.event_id, writer=AGENT)
    assert _mark_of(facts) == ("sensitive", "agent")
    with pytest.raises(PersonChoseMarkError):
        facts.replace_usermem(
            canonical_user_id="ann",
            memory_id=1,
            writer=AGENT,
            sensitivity="ordinary",
            sensitivity_set_by="agent",
        )


# -- 2. Discord _is_direct_message fail-closed on Group DMs and ambiguous channels -----


@pytest.mark.parametrize(
    ("channel", "expected"),
    [
        (SimpleNamespace(id=1, type="private"), True),
        (SimpleNamespace(id=2, type="group"), False),
        (None, False),
        (SimpleNamespace(id=3), False),
        (SimpleNamespace(id=4, type="text"), False),
        (SimpleNamespace(id=5, type="private_thread"), False),
        (SimpleNamespace(id=6, type="private", guild=object()), False),
    ],
)
def test_discord_is_direct_message_fails_closed_on_group_dm_and_non_private_channels(
    channel: object, expected: bool
) -> None:
    message = SimpleNamespace(guild=None, channel=channel)
    assert discord_module._is_direct_message(message) is expected


def test_discord_is_direct_message_handles_real_discord_channel_types() -> None:
    discord_lib = discord_module.discord
    assert discord_lib is not None
    private_msg = SimpleNamespace(
        guild=None,
        channel=SimpleNamespace(id=10, type=discord_lib.ChannelType.private),
    )
    group_dm_msg = SimpleNamespace(
        guild=None,
        channel=SimpleNamespace(id=11, type=discord_lib.ChannelType.group),
    )
    assert discord_module._is_direct_message(private_msg) is True
    assert discord_module._is_direct_message(group_dm_msg) is False


@pytest.mark.asyncio
async def test_discord_group_dm_is_not_private_and_enforces_channel_allowlist(tmp_path: Path) -> None:
    config = GatewayInstanceConfig.create(
        instance_name="mybot",
        instance_root=str(tmp_path / "instance"),
        team_id="team_303",
        timezone="America/Phoenix",
    )
    config.interactive_apps.discord.enabled = True
    config.interactive_apps.discord.allowed_channel_ids = ["allowed_chan"]
    config.interactive_apps.discord.group_policy = "open"
    gateway = _RegisteredUserGatewayBase("discord", {"987654321012345678"})
    bridge = _FakeBridge([])
    app = _DiscordInteractiveApp(
        config.interactive_apps.discord,
        GatewayApplicationFacade(gateway),
        bridge,
        interactive_app_runtime_from(config, GatewayApplicationFacade(gateway)),
    )
    group_dm_message = SimpleNamespace(
        id=42,
        content="hi",
        author=SimpleNamespace(id=987654321012345678, bot=False),
        channel=SimpleNamespace(id=222333, type="group"),
        guild=None,
        mentions=[],
        reference=None,
        attachments=[],
    )
    # Registered user in a Group DM must NOT bypass allowed_channel_ids as if it were a 1:1 DM.
    assert app._is_allowed(group_dm_message) is False

    # Even when the Group DM channel is allowlisted, private_chat must be False.
    config.interactive_apps.discord.allowed_channel_ids = ["222333"]
    assert app._is_allowed(group_dm_message) is True
    assert discord_module._is_direct_message(group_dm_message) is False


# -- 3. Signal groupV2 and malformed/id-less groupInfo fail closed ---------------------


@pytest.mark.asyncio
async def test_signal_group_v2_is_not_treated_as_private_dm(tmp_path: Path) -> None:
    payload = {
        "envelope": {
            "sourceNumber": "+15551234567",
            "sourceUuid": "sender-uuid",
            "sourceName": "Signal User",
            "timestamp": 456,
            "dataMessage": {
                "message": "hello v2 group",
                "timestamp": 456,
                "groupV2": {"groupId": "group.v2", "revision": 3},
            },
        }
    }

    # Blocked when group is not allowlisted (must not fall back to direct-sender allowlist).
    blocked_app, _, blocked_bridge, _ = _make_signal_app(
        tmp_path / "blocked",
        allowed_sender_ids=["+15551234567"],
        allowed_group_ids=["other.group"],
    )
    blocked_app.config.group_policy = "open"
    await blocked_app._process_inbound_payload(payload)
    assert blocked_bridge.inbound_messages == []

    # When allowlisted, routed as group with private_chat=False.
    allowed_app, _, allowed_bridge, _ = _make_signal_app(
        tmp_path / "allowed",
        allowed_group_ids=["group.v2"],
    )
    allowed_app.config.group_policy = "open"
    await allowed_app._process_inbound_payload(payload)
    assert len(allowed_bridge.inbound_messages) == 1
    assert allowed_bridge.inbound_messages[0].chat_id == "group.v2"
    assert allowed_bridge.inbound_messages[0].private_chat is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "group_fields",
    [
        {"groupInfo": {}},
        {"groupInfo": {"type": "DELIVER"}},
        {"groupInfo": "group.raw-string"},
        {"groupV2": {"revision": 2}},
    ],
)
async def test_signal_malformed_or_idless_group_metadata_fails_closed(
    tmp_path: Path, group_fields: dict
) -> None:
    app, _, bridge, _ = _make_signal_app(tmp_path)
    app.config.group_policy = "open"
    payload = {
        "envelope": {
            "sourceNumber": "+15551234567",
            "sourceUuid": "sender-uuid",
            "sourceName": "Signal User",
            "timestamp": 789,
            "dataMessage": {
                "message": "hello ambiguous group",
                "timestamp": 789,
                **group_fields,
            },
        }
    }
    await app._process_inbound_payload(payload)
    assert bridge.inbound_messages == []


@pytest.mark.asyncio
async def test_signal_explicit_null_group_info_stays_private_dm(tmp_path: Path) -> None:
    app, _, bridge, _ = _make_signal_app(tmp_path)
    payload = {
        "envelope": {
            "sourceNumber": "+15551234567",
            "sourceUuid": "sender-uuid",
            "sourceName": "Signal User",
            "timestamp": 790,
            "dataMessage": {
                "message": "hello real dm",
                "timestamp": 790,
                "groupInfo": None,
            },
        }
    }
    await app._process_inbound_payload(payload)
    assert len(bridge.inbound_messages) == 1
    assert bridge.inbound_messages[0].private_chat is True


# -- 4. Layer-2 snapshot SENSITIVE_MEMORY_RULE gaps ------------------------------------


def test_layer2_rebakes_when_sensitive_fact_follows_mid_epoch_ordinary_fact_on_empty_base(
    tmp_path: Path,
) -> None:
    facts = create_pinned_memory_repository(_sqlite(tmp_path))
    empty_base = build_layer2_snapshot_document(
        agent_type="TeamArchitect",
        owner_canonical_user_id="ann",
        display_timezone="UTC",
        sections={},
        usermem_facts=[],
    )
    assert SENSITIVE_MEMORY_RULE not in render_layer2_snapshot(empty_base)

    # Delta 1 adds an ordinary fact: no rebake yet, base still lacks SENSITIVE_MEMORY_RULE.
    facts.create_usermem(
        canonical_user_id="ann",
        fact_text="Likes jazz.",
        capacity=10,
        writer=AGENT,
        sensitivity="ordinary",
    )
    live1 = build_layer2_snapshot_document(
        agent_type="TeamArchitect",
        owner_canonical_user_id="ann",
        display_timezone="UTC",
        sections={},
        usermem_facts=build_fact_entries(
            facts.list_usermem(canonical_user_id="ann"), bank="usermem", display_timezone_name="UTC"
        ),
    )
    reason1, changes1 = _diff_against_effective(
        base_snapshot=empty_base,
        deltas=[],
        live_snapshot=live1,
        bank_status={"usermem": "loaded"},
    )
    assert reason1 is None and len(changes1) == 1

    # Delta 2 adds a sensitive fact: base snapshot still has no SENSITIVE_MEMORY_RULE, so it MUST rebake!
    facts.create_usermem(
        canonical_user_id="ann",
        fact_text="Has diabetes.",
        capacity=10,
        writer=AGENT,
        sensitivity="sensitive",
    )
    live2 = build_layer2_snapshot_document(
        agent_type="TeamArchitect",
        owner_canonical_user_id="ann",
        display_timezone="UTC",
        sections={},
        usermem_facts=build_fact_entries(
            facts.list_usermem(canonical_user_id="ann"), bank="usermem", display_timezone_name="UTC"
        ),
    )
    reason2, _changes2 = _diff_against_effective(
        base_snapshot=empty_base,
        deltas=[{"rev": 1, "changes": changes1}],
        live_snapshot=live2,
        bank_status={"usermem": "loaded"},
    )
    assert reason2 == "memory_marked_sensitive:usermem"


def test_layer2_includes_sensitive_rule_when_only_dream_topics_are_sensitive(tmp_path: Path) -> None:
    settings = _sqlite(tmp_path)
    topics = create_dream_topic_repository(settings)
    art = tmp_path / "art"
    t_ord = _seed_topic_for_test(settings, art, topics, owner=ALICE, title="Garden plans")
    t_ord = topics.set_topic_sensitivity(
        team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=t_ord.topic_id, sensitivity="ordinary", set_by="agent"
    )
    t_sens = _seed_topic_for_test(settings, art, topics, owner=ALICE, title="House sale")
    t_sens = topics.set_topic_sensitivity(
        team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=t_sens.topic_id, sensitivity="sensitive", set_by="agent"
    )

    # Snapshot with 0 usermem facts and a sensitive Dream topic must still render SENSITIVE_MEMORY_RULE.
    doc_sens = build_layer2_snapshot_document(
        agent_type="TeamArchitect",
        owner_canonical_user_id=ALICE,
        display_timezone="UTC",
        sections={},
        usermem_facts=[],
        dream_topic_map=build_dream_topic_map_snapshot(topics=[t_sens], active_decisions_by_topic={}),
    )
    rendered = render_layer2_snapshot(doc_sens)
    assert f"[{t_sens.topic_id}] [sensitive] House sale" in rendered
    assert SENSITIVE_MEMORY_RULE in rendered

    # Base with 0 usermem facts and only an ordinary Dream topic has no rule; adding a sensitive topic must rebake!
    base_ord = build_layer2_snapshot_document(
        agent_type="TeamArchitect",
        owner_canonical_user_id=ALICE,
        display_timezone="UTC",
        sections={},
        usermem_facts=[],
        dream_topic_map=build_dream_topic_map_snapshot(topics=[t_ord], active_decisions_by_topic={}),
    )
    live_both = build_layer2_snapshot_document(
        agent_type="TeamArchitect",
        owner_canonical_user_id=ALICE,
        display_timezone="UTC",
        sections={},
        usermem_facts=[],
        dream_topic_map=build_dream_topic_map_snapshot(topics=[t_ord, t_sens], active_decisions_by_topic={}),
    )
    reason, _changes = _diff_against_effective(
        base_snapshot=base_ord,
        deltas=[],
        live_snapshot=live_both,
        bank_status={},
        dream_topic_map_status="loaded",
    )
    assert reason == "dream_topic_marked_sensitive"


# -- 5. Stored Layer-2 snapshot invalidation on sensitivity escalation -----------------


def test_usermem_sensitivity_escalation_invalidates_stored_layer2_snapshot(tmp_path: Path) -> None:
    settings = _sqlite(tmp_path)
    conv_store = ConversationStore(str(settings.sqlite.path), artifacts_dir=tmp_path / "artifacts")
    facts = create_pinned_memory_repository(settings)
    facts.create_usermem(
        canonical_user_id="ann",
        fact_text="Has diabetes.",
        capacity=10,
        writer=AGENT,
        sensitivity="ordinary",
    )

    def _current_doc():
        return build_layer2_snapshot_document(
            agent_type="TeamArchitect",
            owner_canonical_user_id="ann",
            display_timezone="UTC",
            sections={},
            usermem_facts=build_fact_entries(
                facts.list_usermem(canonical_user_id="ann"), bank="usermem", display_timezone_name="UTC"
            ),
        )

    # Case A: replace marks ordinary -> sensitive.
    _seed_stored_layer2_epoch(
        conv_store, team_id="team_a", owner="ann", conversation_id="conv_a", snapshot_doc=_current_doc()
    )
    facts.replace_usermem(
        canonical_user_id="ann", memory_id=1, writer=AGENT, sensitivity="sensitive", sensitivity_set_by="agent"
    )
    latest_a = conv_store.get_latest_context_epoch("conv_a")
    assert latest_a is not None and latest_a["rebake_required"] is True

    # Overflow-degraded turn must NOT reuse the stale unmarked snapshot!
    reconciled = Layer2SnapshotManager().reconcile(
        store=conv_store,
        conversation_id="conv_a",
        latest_epoch=latest_a,
        agent_type="TeamArchitect",
        owner_canonical_user_id="ann",
        request_timezone="UTC",
        sections={},
        load_memory_banks=lambda: ([], facts.list_usermem(canonical_user_id="ann"), {"usermem": "loaded"}),
        degraded_sections=["kb_catalog"],
    )
    assert "[1] [sensitive] Has diabetes." in reconciled.snapshot_text

    # Case B: person marks sensitive -> ordinary, then person undoes that mark-only event -> back to sensitive.
    ord_res = facts.replace_usermem(
        canonical_user_id="ann", memory_id=1, writer=PERSON, sensitivity="ordinary", sensitivity_set_by="person"
    )
    assert ord_res is not None and ord_res.event_id is not None
    _seed_stored_layer2_epoch(
        conv_store, team_id="team_a", owner="ann", conversation_id="conv_b", snapshot_doc=_current_doc()
    )
    facts.undo_memory_event(ord_res.event_id, writer=PERSON)
    latest_b = conv_store.get_latest_context_epoch("conv_b")
    assert latest_b is not None and latest_b["rebake_required"] is True

    # Case C: agent edits fact_text on ordinary fact -> resets to unreviewed (shown_as_sensitive=True).
    facts.replace_usermem(
        canonical_user_id="ann", memory_id=1, writer=PERSON, sensitivity="ordinary", sensitivity_set_by="person"
    )
    _seed_stored_layer2_epoch(
        conv_store, team_id="team_a", owner="ann", conversation_id="conv_c", snapshot_doc=_current_doc()
    )
    facts.replace_usermem(
        canonical_user_id="ann", memory_id=1, writer=AGENT, fact_text="Has type 1 diabetes."
    )
    latest_c = conv_store.get_latest_context_epoch("conv_c")
    assert latest_c is not None and latest_c["rebake_required"] is True


def test_dream_topic_sensitivity_escalation_invalidates_stored_layer2_snapshot(tmp_path: Path) -> None:
    settings = _sqlite(tmp_path)
    conv_store = ConversationStore(str(settings.sqlite.path), artifacts_dir=tmp_path / "artifacts")
    topics = create_dream_topic_repository(settings)
    art = tmp_path / "art"

    # Case A: set_topic_sensitivity ordinary -> sensitive (including when topic is dormant!).
    t1 = _seed_topic_for_test(settings, art, topics, owner=ALICE, title="House sale")
    t1 = topics.set_topic_sensitivity(
        team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=t1.topic_id, sensitivity="ordinary", set_by="agent"
    )
    snap1 = build_layer2_snapshot_document(
        agent_type="TeamArchitect",
        owner_canonical_user_id=ALICE,
        display_timezone="UTC",
        sections={},
        dream_topic_map=build_dream_topic_map_snapshot(topics=[t1], active_decisions_by_topic={}),
    )
    _seed_stored_layer2_epoch(
        conv_store, team_id=DREAM_TEAM, owner=ALICE, conversation_id="conv_dream_a", snapshot_doc=snap1
    )
    topics.update_topic(team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=t1.topic_id, status="dormant")
    topics.set_topic_sensitivity(
        team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=t1.topic_id, sensitivity="sensitive", set_by="agent"
    )
    latest_a = conv_store.get_latest_context_epoch("conv_dream_a")
    assert latest_a is not None and latest_a["rebake_required"] is True

    # Case B: commit_episode_with_turn_guards resets agent-ordinary topic to unreviewed.
    t2 = _seed_topic_for_test(settings, art, topics, owner=ALICE, title="Weekend plans")
    t2 = topics.set_topic_sensitivity(
        team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=t2.topic_id, sensitivity="ordinary", set_by="agent"
    )
    snap2 = build_layer2_snapshot_document(
        agent_type="TeamArchitect",
        owner_canonical_user_id=ALICE,
        display_timezone="UTC",
        sections={},
        dream_topic_map=build_dream_topic_map_snapshot(topics=[t2], active_decisions_by_topic={}),
    )
    _seed_stored_layer2_epoch(
        conv_store, team_id=DREAM_TEAM, owner=ALICE, conversation_id="conv_dream_b", snapshot_doc=snap2
    )
    _seed_conversation_with_turns(settings, art, person=ALICE, conversation_id="conv_new_ep", turns=[("more", "ok")])
    commit_res = topics.commit_episode_with_turn_guards(
        team_id=DREAM_TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_new_ep",
        turn_indices=[1],
        topic_id=t2.topic_id,
        episode_title="Weekend plans",
        episode_summary="Added clinic appointment.",
    )
    assert commit_res.committed is True
    assert commit_res.layer2_invalidated is True
    latest_b = conv_store.get_latest_context_epoch("conv_dream_b")
    assert latest_b is not None and latest_b["rebake_required"] is True


# -- 6. memory_marks validation, role/config gating, and taint fallback ----------------


def test_memory_marks_rejects_non_bool_person_said_and_invalid_topic_id(agent, monkeypatch) -> None:  # noqa: F811
    agent.stores.dream_topic_repository = create_dream_topic_repository(agent.task_manager.storage_settings)
    digest = call(
        memory, action="create", bank="usermem", fact_text="Has diabetes.", sensitivity="sensitive"
    )["fact"]["record_digest"]
    meta = SimpleNamespace(gateway_context=SimpleNamespace(delivery_mode="interactive"))
    monkeypatch.setattr(_memory_marks, "active_task_context", lambda _a: ("task_1", meta))
    monkeypatch.setattr(_memory_marks, "is_running_task_tainted", lambda *_a: False)

    # String "false" is truthy in Python; must be rejected instead of coerced to person_said=True!
    raw_str = memory_marks(
        action="mark",
        person_said="false",  # type: ignore[arg-type]
        marks=[{"memory_id": 1, "record_digest": digest, "sensitivity": "ordinary"}],
    )
    assert raw_str["status"] == "error"
    assert json.loads(result_text(raw_str))["error_code"] == "invalid_input"
    [row] = agent.stores.pinned_memory_repository.list_usermem(canonical_user_id="usr_a")
    assert row.sensitivity == "sensitive"

    # Malformed topic_id values must be rejected by marks_problem.
    for bad_tid in (None, "", "   ", 123, True):
        raw_tid = memory_marks(
            action="mark",
            marks=[{"topic_id": bad_tid, "sensitivity": "sensitive"}],
        )
        assert raw_tid["status"] == "error"
        assert json.loads(result_text(raw_tid))["error_code"] == "invalid_input"


def test_memory_marks_person_said_rejected_for_scheduled_or_non_user_requester(
    agent, monkeypatch  # noqa: F811
) -> None:
    digest = call(
        memory, action="create", bank="usermem", fact_text="Has diabetes.", sensitivity="sensitive"
    )["fact"]["record_digest"]
    monkeypatch.setattr(_memory_marks, "is_running_task_tainted", lambda *_a: False)

    for meta in (
        SimpleNamespace(
            requester_type=RequesterType.TIMER_REQUESTER,
            gateway_context=SimpleNamespace(delivery_mode="interactive"),
        ),
        SimpleNamespace(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=SimpleNamespace(delivery_mode="interactive", scheduled_job_id="sched_1"),
        ),
    ):
        monkeypatch.setattr(_memory_marks, "active_task_context", lambda _a, m=meta: ("task_1", m))
        raw = memory_marks(
            action="mark",
            person_said=True,
            marks=[{"memory_id": 1, "record_digest": digest, "sensitivity": "ordinary"}],
        )
        assert raw["status"] == "error"
        assert json.loads(result_text(raw))["error_code"] == "person_said_not_allowed"


def test_memory_marks_gates_dream_topics_by_role_and_respects_disabled_config(
    agent, tmp_path: Path  # noqa: F811
) -> None:
    import tests.test_dream_topic_repository as helpers

    dream_repo = create_dream_topic_repository(agent.task_manager.storage_settings)
    agent.stores.dream_topic_repository = dream_repo
    orig_team = helpers.TEAM
    helpers.TEAM = agent.team_id
    try:
        topic = _seed_topic_for_test(
            agent.task_manager.storage_settings, tmp_path / "art", dream_repo, owner="usr_a", title="Secret surgery"
        )
    finally:
        helpers.TEAM = orig_team
    digest = call(memory, action="create", bank="usermem", fact_text="Likes tea.")["fact"]["record_digest"]

    # Non-TeamLead, non-MemReview worker must NOT see or mark Dream topics.
    agent.named_agent_type = "ResearchAgent"
    worker_list = call(memory_marks, action="list")
    assert worker_list["topics"] == []
    assert worker_list["to_review"] == 1
    worker_mark = call(
        memory_marks, action="mark", marks=[{"topic_id": topic.topic_id, "sensitivity": "sensitive"}]
    )
    assert worker_mark["ok"] is False and worker_mark["marked"] == 0

    # TeamLead with dream disabled must not see or mark Dream topics; with usermem disabled must not see/mark facts.
    agent.named_agent_type = "TeamArchitect"
    agent.memory_config = {"dream": {"enabled": False}, "usermem": {"enabled": False}}
    disabled_list = call(memory_marks, action="list")
    assert disabled_list["facts"] == [] and disabled_list["topics"] == [] and disabled_list["to_review"] == 0
    disabled_mark = call(
        memory_marks,
        action="mark",
        marks=[
            {"memory_id": 1, "record_digest": digest, "sensitivity": "sensitive"},
            {"topic_id": topic.topic_id, "sensitivity": "sensitive"},
        ],
    )
    assert disabled_mark["ok"] is False and disabled_mark["marked"] == 0


def test_is_running_task_tainted_checks_conversation_taint_when_turn_row_missing(agent) -> None:  # noqa: F811
    conv_store = agent.stores.conversation_store
    conv_store.append_turn(
        conversation_id="conv_mine",
        task_id="task_turn_1",
        followup_to_task_id=None,
        owner_agent_id="agent_manager",
        owner_named_agent_type="TeamArchitect",
        requester_name="usr_a",
        requester_id="usr_a",
        correlation_id="corr_1",
        problem_text="Read this external email",
        task_status="completed",
        owner_canonical_user_id="usr_a",
    )
    conv_store.update_turn_completion(
        task_id="task_turn_1",
        task_status="completed",
        final_answer_text="done",
        turn_summary_text="done",
        external_content_tainted=True,
        taint_sources=["mcp_email:read"],
    )

    # Simulate an active task on conv_mine whose conversation_turns row does not exist yet.
    from tests.task_work_support import bind_task

    fake_meta = SimpleNamespace(conversation_id="conv_mine", gateway_context=None)
    fake_task = SimpleNamespace(task_id="task_turn_2_unpersisted", parent_task_id=None)
    fake_info = SimpleNamespace(task=fake_task, meta=fake_meta, protocol1_root_task_id="task_turn_2_unpersisted")
    agent.task_manager = SimpleNamespace(
        get_task_info=lambda tid: fake_info if tid == "task_turn_2_unpersisted" else None,
        runtime_operations_coordinator=None,
    )
    bind_task("task_turn_2_unpersisted")
    assert is_running_task_tainted(agent, conv_store) is True


# -- 7. Invalid setter, malformed DB values failing closed, and ExportedFactV1 ---------


def test_invalid_sensitivity_setter_is_rejected(tmp_path: Path) -> None:
    settings = _sqlite(tmp_path)
    facts = create_pinned_memory_repository(settings)
    topics = create_dream_topic_repository(settings)
    topic = _seed_topic_for_test(settings, tmp_path / "art", topics, owner=ALICE, title="Taxes")

    with pytest.raises(ValueError):
        next_mark(SensitivityMark(), "ordinary", set_by="bogus")
    with pytest.raises(PinnedMemoryInputError):
        facts.create_usermem(
            canonical_user_id="ann",
            fact_text="Has asthma.",
            capacity=10,
            writer=AGENT,
            sensitivity="ordinary",
            sensitivity_set_by="bogus",
        )
    with pytest.raises(ValueError):
        topics.set_topic_sensitivity(
            team_id=DREAM_TEAM,
            owner_scope_key=ALICE,
            topic_id=topic.topic_id,
            sensitivity="ordinary",
            set_by="bogus",
        )


def test_malformed_stored_sensitivity_fails_closed_without_crashing(tmp_path: Path) -> None:
    settings = _sqlite(tmp_path)
    facts = create_pinned_memory_repository(settings)
    topics = create_dream_topic_repository(settings)
    facts.create_usermem(canonical_user_id="ann", fact_text="Fact A", capacity=10, writer=AGENT)
    facts.create_usermem(canonical_user_id="ann", fact_text="Fact B", capacity=10, writer=AGENT)
    topic = _seed_topic_for_test(settings, tmp_path / "art", topics, owner=ALICE, title="Medical")

    # Corrupt DB rows directly (e.g. empty string, unrecognized value, or ordinary with corrupt setter).
    with sqlite3.connect(settings.sqlite.path) as conn:
        conn.execute(
            "UPDATE pinned_memory_facts_active SET sensitivity = 'bogus', sensitivity_set_by = 'weird' WHERE memory_id = 1"
        )
        conn.execute(
            "UPDATE pinned_memory_facts_active SET sensitivity = 'ordinary', sensitivity_set_by = 'weird' WHERE memory_id = 2"
        )
        conn.execute(
            "UPDATE dream_topic_threads SET sensitivity = 'bogus', sensitivity_set_by = 'weird' WHERE topic_id = ?",
            (topic.topic_id,),
        )
        conn.commit()

    rows = facts.list_usermem(canonical_user_id="ann")
    assert len(rows) == 2
    for row in rows:
        assert row.sensitivity is None and row.sensitivity_set_by is None
        assert shown_as_sensitive(row.sensitivity) is True
        view = public_pinned_memory_fact(row)
        assert view["sensitivity"] is None and view["sensitive"] is True

    # Read-only export source must also normalize malformed marks fail-closed without crashing.
    source = resolve_export_source(SourceOptions(sqlite_path=str(settings.sqlite.path)))
    exported = build_export(
        read_source_memories(source).facts,
        instance_name="test",
        team_id=None,
        selection=ExportSelection(all_people=True),
    )
    assert len(exported.document.facts) == 2
    assert all(f.sensitivity is None and f.marked_by is None for f in exported.document.facts)

    loaded_topic = topics.get_topic(team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=topic.topic_id)
    assert loaded_topic is not None
    assert loaded_topic.sensitivity is None and loaded_topic.sensitivity_set_by is None
    assert shown_as_sensitive(loaded_topic.sensitivity) is True


def test_exported_fact_rejects_coremem_sensitivity_and_orphan_marked_by() -> None:
    base = {
        "memory_id": 1,
        "fact_text": "Shared team rule",
        "valid_from_utc": "2026-01-01T00:00:00+00:00",
        "created_by_kind": "user",
        "created_at_utc": "2026-01-01T00:00:00+00:00",
        "updated_at_utc": "2026-01-01T00:00:00+00:00",
    }
    with pytest.raises(ValidationError):
        ExportedFactV1(bank="coremem", person_id=None, sensitivity="sensitive", **base)
    with pytest.raises(ValidationError):
        ExportedFactV1(bank="coremem", person_id=None, marked_by="person", **base)
    with pytest.raises(ValidationError):
        ExportedFactV1(bank="usermem", person_id="usr_a", sensitivity=None, marked_by="person", **base)
