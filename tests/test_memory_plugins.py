from __future__ import annotations

from tests.memory_support import SYSTEM_MEMORY_WRITER
from pathlib import Path

import pytest

from custom_agents.context_engine import ContextAssemblyRequest
from custom_agents.memory_plugins.config import (
    normalize_memory_config,
)
from custom_agents.memory_plugins.hydration import CorememHydrationPlugin, UsermemHydrationPlugin
from custom_agents.memory_plugins.manager import MemoryPluginManager
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.pinned_memory_repository import PinnedMemoryFactRow
from storage.pinned_memory_repository import SqlitePinnedMemoryRepository


def _request(*, canonical_user_id: str | None = "user_123") -> ContextAssemblyRequest:
    task = Task(
        task_id="task_plugin_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Use memory plugins.",
    )
    return ContextAssemblyRequest(
        incoming_content=task,
        execution_task_id=task.task_id,
        incoming_header=MessageHeader(),
        incoming_meta=MessageMeta(
            conversation_id="conversation_plugin_1",
            gateway_context=GatewayContext(canonical_user_id=canonical_user_id),
        ),
        identity_meta=MessageMeta(
            conversation_id="conversation_plugin_1",
            gateway_context=GatewayContext(canonical_user_id=canonical_user_id),
        ),
        incoming_message_json="{}",
    )


def _row(*, bank: str, team_id: str = "", canonical_user_id: str = "", memory_id: int = 1, text: str = "Pinned fact") -> PinnedMemoryFactRow:
    return PinnedMemoryFactRow(
        bank=bank,
        team_id=team_id,
        canonical_user_id=canonical_user_id,
        memory_id=memory_id,
        fact_uuid=f"fact_{memory_id}",
        fact_text=text,
        valid_from_utc="2026-01-01T00:00:00+00:00",
        invalid_after_utc=None,
        tags_json='["tag"]',
        metadata_json='{"source":"test"}',
        source_conversation_id=None,
        source_task_id=None,
        source_turn_index=None,
        source_gateway_session_key=None,
        source_channel_name=None,
        source_chat_id=None,
        source_thread_id=None,
        created_by_kind="test",
        created_by_id=None,
        created_by_display_name=None,
        created_at_utc="2026-01-01T00:00:00+00:00",
        updated_at_utc="2026-01-01T00:00:00+00:00",
    )


class _PinnedRepo:
    def list_coremem(self, *, team_id: str, now_utc: str | None = None, sort: str = "memory_id"):
        assert team_id == "team_test"
        return [_row(bank="coremem", team_id=team_id, text="Team fact")]

    def list_usermem(self, *, canonical_user_id: str, now_utc: str | None = None, sort: str = "memory_id"):
        assert canonical_user_id == "user_123"
        return [_row(bank="usermem", canonical_user_id=canonical_user_id, text="User fact")]


def test_memreview_prompt_requires_event_id_undo_notice() -> None:
    prompt = Path("ua_definitions/agent_definitions/prompts/memory_review.md").read_text(encoding="utf-8")

    assert "using the `notify_user(target=...)` target given in the review job" in prompt
    assert "returned event id" in prompt
    assert "/coremem undo <event_id>" in prompt
    assert "/usermem undo <event_id>" in prompt


def test_unknown_memory_plugin_id_fails_config_validation() -> None:
    with pytest.raises(ValueError, match="Unknown memory plugin"):
        normalize_memory_config({"plugins": {"order": ["coremem", "not_a_plugin"]}})


def test_invalid_memory_notification_delivery_target_fails_config_validation() -> None:
    with pytest.raises(ValueError, match="agent.memory.notifications.delivery_target"):
        normalize_memory_config({"notifications": {"delivery_target": "discord"}})


@pytest.mark.parametrize("plugin_id", [
    "user_profile_summary", "team_profile_summary",
    "long_term_profile_full", "memory_graph_retrieval", "unknown_plugin",
])
@pytest.mark.parametrize("location", ["order", "enabled_settings", "disabled_settings"])
def test_unsupported_memory_plugins_are_rejected(plugin_id: str, location: str) -> None:
    plugins = (
        {"order": ["coremem", plugin_id]}
        if location == "order"
        else {plugin_id: {"enabled": location == "enabled_settings"}}
    )

    with pytest.raises(ValueError, match=f"Unknown memory plugin id\\(s\\): {plugin_id}"):
        normalize_memory_config({"plugins": plugins})


@pytest.mark.parametrize("owner", ["defaults", "override", "agent"])
def test_configuration_rejects_removed_plugins_even_with_hydration_disabled(owner, tmp_path):
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.task_manager import TaskManager
    from runtime_settings.agents import AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings

    memory = {
        "plugin_manager": {"enabled": False},
        "plugins": {"memory_graph_retrieval": {"enabled": False}},
    }
    with pytest.raises(ValueError, match="Unknown memory plugin id"):
        if owner == "agent":
            # Its own task store: the default one opens dbs/task_history.db in the current folder.
            UniversalAgent(
                role="validation", tools=[], memory_config=memory,
                task_manager=TaskManager(db_path=str(tmp_path / "tasks.db")),
            )
        else:
            model = AgentRuntimeDefaultsSettings if owner == "defaults" else AgentRuntimeOverrideSettings
            model(memory=memory)


def test_coremem_and_usermem_hydration_enforce_scope() -> None:
    # Stands in for the verified person (tests/test_memory_verified_person.py checks the real one).
    manager = MemoryPluginManager(
        agent_id="agent_1",
        team_id="team_test",
        named_agent_type="TeamArchitect",
        verified_person_of=lambda meta: meta.gateway_context.canonical_user_id,
        pinned_memory_repository=_PinnedRepo(),
        hydration_plugins=[CorememHydrationPlugin(), UsermemHydrationPlugin()],
    )

    sections = manager.hydrate(_request())
    unregistered_sections = manager.hydrate(_request(canonical_user_id=None))

    assert [section.name for section in sections] == ["coremem", "usermem"]
    assert "Team fact" in sections[0].text
    assert "User fact" in sections[1].text
    assert [section.name for section in unregistered_sections] == ["coremem"]


def test_memory_plugin_manager_prunes_expired_pinned_memory(tmp_path: Path) -> None:
    repository = SqlitePinnedMemoryRepository(str(tmp_path / "memory.db"))
    repository.create_coremem(
        writer=SYSTEM_MEMORY_WRITER,
        team_id="team_test",
        fact_text="Expired team fact",
        capacity=5,
        invalid_after_utc="2026-01-01T00:00:00+00:00",
    )
    manager = MemoryPluginManager(
        agent_id="agent_1",
        team_id="team_test",
        named_agent_type="TeamArchitect",
        verified_person_of=lambda _meta: None,
        pinned_memory_repository=repository,
        hydration_plugins=[],
    )

    results = manager.prune("2026-06-10T00:00:00+00:00")

    assert any(result.plugin_id == "pinned_memory_pruner" and result.pruned_count == 1 for result in results)
    assert repository.list_coremem(team_id="team_test") == []


def test_fact_summary_defaults_are_consistent_across_schemas_and_example(tmp_path: Path) -> None:
    import yaml

    from assistant_gateway.config import GatewayInstanceConfig, dump_instance_config_yaml
    from custom_agents.memory_plugins.config import DEFAULT_MEMORY_CONFIG
    from default_values import AGENT_DEFAULTS
    from runtime_settings.memory import DEFAULT_FACT_SUMMARY_MAX_CHARS, DEFAULT_FACT_SUMMARY_MIN_CHARS

    assert AGENT_DEFAULTS.memory.value["review"]["fact_summary_min_chars"] == DEFAULT_FACT_SUMMARY_MIN_CHARS == 400
    assert AGENT_DEFAULTS.memory.value["review"]["fact_summary_max_chars"] == DEFAULT_FACT_SUMMARY_MAX_CHARS == 240
    assert DEFAULT_MEMORY_CONFIG["review"]["fact_summary_min_chars"] == 400
    assert DEFAULT_MEMORY_CONFIG["review"]["fact_summary_max_chars"] == 240

    example = yaml.safe_load(Path("config.example.yaml").read_text(encoding="utf-8"))
    assert example["agent"]["memory"]["review"]["fact_summary_min_chars"] == 400
    assert example["agent"]["memory"]["review"]["fact_summary_max_chars"] == 240

    instance = GatewayInstanceConfig.create(
        instance_name="alpha",
        instance_root=str(tmp_path / "inst"),
        team_id="team_a",
        timezone="UTC",
    )
    rendered = dump_instance_config_yaml(instance.to_yaml_dict())
    assert "fact_summary_min_chars: 400" in rendered
    assert "fact_summary_max_chars: 240" in rendered
    assert "summarized in the background for compact context" in rendered
    assert "Maximum length in characters of a stored fact summary" in rendered


@pytest.mark.parametrize(
    ("review_override", "match"),
    [
        ({"fact_summary_min_chars": True}, "fact_summary_min_chars must be an integer"),
        ({"fact_summary_min_chars": 400.0}, "fact_summary_min_chars must be an integer"),
        ({"fact_summary_min_chars": "400"}, "fact_summary_min_chars must be an integer"),
        ({"fact_summary_min_chars": None}, "fact_summary_min_chars must be an integer"),
        ({"fact_summary_max_chars": False}, "fact_summary_max_chars must be an integer"),
        ({"fact_summary_max_chars": "240"}, "fact_summary_max_chars must be an integer"),
        ({"fact_summary_min_chars": 49}, "at least 50"),
        ({"fact_summary_max_chars": 19}, "at least 20"),
        ({"fact_summary_min_chars": 5000, "fact_summary_max_chars": 4001}, "at most 4000"),
        ({"fact_summary_max_chars": 400}, "must be less than"),
        ({"fact_summary_min_chars": 200}, "must be less than"),
        ({"fact_summary_min_chars": 200, "fact_summary_max_chars": 200}, "must be less than"),
    ],
)
def test_fact_summary_settings_reject_invalid_values_on_merged_config(
    review_override: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        normalize_memory_config({"review": review_override})


def test_fact_summary_settings_accept_minimum_boundary_values() -> None:
    normalized = normalize_memory_config(
        {"review": {"fact_summary_min_chars": 50, "fact_summary_max_chars": 20}}
    )
    assert normalized["review"]["fact_summary_min_chars"] == 50
    assert normalized["review"]["fact_summary_max_chars"] == 20

    tight = normalize_memory_config(
        {"review": {"fact_summary_min_chars": 50, "fact_summary_max_chars": 49}}
    )
    assert tight["review"]["fact_summary_max_chars"] == 49

    ceiling = normalize_memory_config(
        {"review": {"fact_summary_min_chars": 4001, "fact_summary_max_chars": 4000}}
    )
    assert ceiling["review"]["fact_summary_max_chars"] == 4000


def test_fact_summary_per_type_override_validates_ordering_on_merged_settings(tmp_path: Path) -> None:
    import yaml

    from assistant_gateway.config import GatewayInstanceConfig
    from config_loader import CONFIG_SCHEMA_VERSION, Config, load_config, resolve_agent_type_settings
    from runtime_settings.agents import AgentRuntimeOverrideSettings

    # A per-type override may set only one bound, so ordering is checked against the merged team settings.
    override = AgentRuntimeOverrideSettings(memory={"review": {"fact_summary_max_chars": 600}})
    assert override.memory == {"review": {"fact_summary_max_chars": 600}}

    # When both keys are present in the partial override, max >= min is rejected immediately.
    with pytest.raises(ValueError, match="must be less than"):
        AgentRuntimeOverrideSettings(
            memory={"review": {"fact_summary_min_chars": 200, "fact_summary_max_chars": 200}}
        )

    # Merged instance config: team default min=1000 + per-type override max=600 is valid.
    base = GatewayInstanceConfig.create(
        instance_name="alpha",
        instance_root=str(tmp_path / "inst"),
        team_id="team_a",
        timezone="UTC",
    ).to_yaml_dict()
    base["agent"]["memory"]["review"]["fact_summary_min_chars"] = 1000
    base["agent_types"] = {"TeamLead": {"agent": {"memory": {"review": {"fact_summary_max_chars": 600}}}}}
    valid_instance = GatewayInstanceConfig.model_validate(base)
    assert valid_instance.agent.memory["review"]["fact_summary_min_chars"] == 1000
    assert valid_instance.agent_types["TeamLead"].agent.memory["review"]["fact_summary_max_chars"] == 600

    # Merged instance config: an invalid per-type override names the offending agent type and base source.
    invalid = GatewayInstanceConfig.create(
        instance_name="alpha",
        instance_root=str(tmp_path / "inst2"),
        team_id="team_a",
        timezone="UTC",
    ).to_yaml_dict()
    invalid["agent_types"] = {
        "TeamLead": {"agent": {"memory": {"review": {"fact_summary_max_chars": 200}}}},
        "WebResearchAgent": {"agent": {"memory": {"review": {"fact_summary_max_chars": 600}}}},
    }
    with pytest.raises(
        ValueError,
        match=r"agent_types\.WebResearchAgent\.agent\.memory\.review\.fact_summary_max_chars \(600\) must be less than fact_summary_min_chars \(400, from agent\.memory\.review\)",
    ):
        GatewayInstanceConfig.model_validate(invalid)

    # Merged instance config: a per-type min below the team max names the agent type and team source too.
    invalid_min = GatewayInstanceConfig.create(
        instance_name="alpha",
        instance_root=str(tmp_path / "inst3"),
        team_id="team_a",
        timezone="UTC",
    ).to_yaml_dict()
    invalid_min["agent_types"] = {
        "WebResearchAgent": {"agent": {"memory": {"review": {"fact_summary_min_chars": 200}}}},
    }
    with pytest.raises(
        ValueError,
        match=r"fact_summary_max_chars \(240, from agent\.memory\.review\) must be less than agent_types\.WebResearchAgent\.agent\.memory\.review\.fact_summary_min_chars \(200\)",
    ):
        GatewayInstanceConfig.model_validate(invalid_min)

    # Generic config.yaml loader + resolve_agent_type_settings: valid cross-layer merge succeeds.
    valid_yaml = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "agent": {"memory": {"review": {"fact_summary_min_chars": 1000}}},
        "agent_types": {"TeamLead": {"agent": {"memory": {"review": {"fact_summary_max_chars": 600}}}}},
    }
    valid_path = tmp_path / "valid_config.yaml"
    valid_path.write_text(yaml.safe_dump(valid_yaml, sort_keys=False), encoding="utf-8")
    loaded = load_config(str(valid_path), search_default_paths=False)
    resolved = resolve_agent_type_settings(loaded, agent_type="TeamLead")
    assert resolved["memory_config"]["review"]["fact_summary_min_chars"] == 1000
    assert resolved["memory_config"]["review"]["fact_summary_max_chars"] == 600

    # Generic config.yaml loader + resolve_agent_type_settings: invalid per-type override names the offending type.
    invalid_yaml = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "agent": {"memory": {"review": {"fact_summary_min_chars": 400}}},
        "agent_types": {
            "TeamLead": {"agent": {"memory": {"review": {"fact_summary_max_chars": 200}}}},
            "WebResearchAgent": {"agent": {"memory": {"review": {"fact_summary_max_chars": 600}}}},
        },
    }
    invalid_path = tmp_path / "invalid_config.yaml"
    invalid_path.write_text(yaml.safe_dump(invalid_yaml, sort_keys=False), encoding="utf-8")
    expected_msg = (
        r"agent_types\.WebResearchAgent\.agent\.memory\.review\.fact_summary_max_chars \(600\) "
        r"must be less than fact_summary_min_chars \(400, from agent\.memory\.review\)"
    )
    with pytest.raises(ValueError, match=expected_msg):
        load_config(str(invalid_path), search_default_paths=False)
    with pytest.raises(ValueError, match=expected_msg):
        resolve_agent_type_settings(Config(invalid_yaml), agent_type="TeamLead")
