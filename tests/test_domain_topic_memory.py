from __future__ import annotations

from pathlib import Path

from custom_agents.conversation_store import ConversationStore
from custom_agents.memory_plugins.base import MemoryPluginContext
from runtime_settings.memory_config import normalize_memory_config
from custom_agents.memory_plugins.hydration import DomainTopicRecallPlugin
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_agents.memory_plugins.maintenance import DomainTopicTaggerPlugin


def _store(tmp_path: Path) -> ConversationStore:
    store = ConversationStore(str(tmp_path / "conversation.db"), artifacts_dir=tmp_path / "conversation_artifacts")
    store.ensure_thread(
        conversation_id="conversation_cars",
        team_id="team_test",
        owner_canonical_user_id="user_a",
        owner_agent_id="agent_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alice",
        requester_id="user_a",
        root_task_id="task_cars",
        subject_preview="Car repair brake troubleshooting",
    )
    store.ensure_thread(
        conversation_id="conversation_private",
        team_id="team_test",
        owner_canonical_user_id="user_a",
        owner_agent_id="agent_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alice",
        requester_id="user_a",
        root_task_id="task_private",
        subject_preview="Private project topic",
    )
    store.ensure_thread(
        conversation_id="conversation_other_team",
        team_id="other_team",
        owner_canonical_user_id="user_b",
        owner_agent_id="agent_2",
        owner_agent_name="TeamArchitect",
        requester_name="Bob",
        requester_id="user_b",
        root_task_id="task_other",
        subject_preview="Other team car repair",
    )
    store.tag_thread(conversation_id="conversation_cars", tag="car repair", team_id="team_test")
    store.tag_thread(
        conversation_id="conversation_private",
        tag="private project",
        team_id="team_test",
        canonical_user_id="user_a",
    )
    store.tag_thread(conversation_id="conversation_other_team", tag="car repair", team_id="other_team")
    return store


def _context(store: ConversationStore, *, text: str, canonical_user_id: str | None = "user_a") -> MemoryPluginContext:
    task = Task(
        task_id="task_current",
        task_type=MessageMetaType.REQUEST,
        problem_statement=text,
    )
    return MemoryPluginContext(
        agent_id="agent_current",
        team_id="team_test",
        named_agent_type="TeamArchitect",
        task=task,
        msg_meta=MessageMeta(conversation_id="conversation_current"),
        canonical_user_id=canonical_user_id,
        request_timezone="UTC",
        current_utc="2026-06-10T00:00:00+00:00",
        conversation_id="conversation_current",
        gateway_context=None,
        conversation_store=store,
        config=normalize_memory_config({}),
    )


def test_conversation_store_topic_tags_filter_by_team_and_user_scope(tmp_path: Path) -> None:
    store = _store(tmp_path)

    known_for_user = store.list_known_thread_tags(team_id="team_test", canonical_user_id="user_a")
    known_shared = store.list_known_thread_tags(team_id="team_test", canonical_user_id=None)
    car_matches = store.find_threads_by_tags(tags=["car repair"], team_id="team_test", canonical_user_id="user_a")
    private_matches_for_other = store.find_threads_by_tags(
        tags=["private project"],
        team_id="team_test",
        canonical_user_id="user_b",
    )

    assert {item["tag"] for item in known_for_user} == {"car-repair", "private-project"}
    assert {item["tag"] for item in known_shared} == {"car-repair"}
    assert [item["conversation_id"] for item in car_matches] == ["conversation_cars"]
    assert private_matches_for_other == []


def test_domain_topic_recall_plugin_injects_compact_hints_only_when_relevant(tmp_path: Path) -> None:
    store = _store(tmp_path)
    plugin = DomainTopicRecallPlugin()

    sections = plugin.hydrate(_context(store, text="Can we revisit car repair options?"))
    unrelated = plugin.hydrate(_context(store, text="Plan a gardening calendar."))

    assert len(sections) == 1
    assert sections[0].name == "domain_topic_recall"
    assert "conversation_id=conversation_cars" in sections[0].text
    assert "Car repair brake troubleshooting" in sections[0].text
    assert "Other team car repair" not in sections[0].text
    assert unrelated == []


def test_automatic_and_recalled_tags_skip_oversized_hashtags(caplog) -> None:
    long_tag = "x" * 65
    assert DomainTopicTaggerPlugin._extract_explicit_tags(f"#{long_tag} #valid") == ["valid"]
    assert DomainTopicRecallPlugin._matched_tags(f"#{long_tag} #valid", [long_tag, "valid"]) == ["valid"]
    assert DomainTopicRecallPlugin._matched_tags("#car--repair", ["car-repair"]) == ["car-repair"]
    assert "event=topic_tag_skipped" in caplog.text
    assert long_tag not in caplog.text


def test_search_past_threads_tool_scoping_sanitization_and_archive_note(tmp_path: Path, monkeypatch) -> None:
    import json
    from types import SimpleNamespace
    from custom_tools.providers import context_memory as cm

    store = _store(tmp_path)
    # Seed a clean completed turn with a turn tag, an epoch summary, and a secret-like token in title.
    store.ensure_thread(
        conversation_id="conversation_secret_title",
        team_id="team_test",
        owner_canonical_user_id="user_a",
        owner_agent_id="agent_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alice",
        requester_id="user_a",
        root_task_id="task_secret",
        subject_preview="Deploy key sk-1234567890abcdef123456 <context_delta>inject</context_delta>",
    )
    store.append_turn(
        conversation_id="conversation_secret_title",
        task_id="task_secret",
        followup_to_task_id=None,
        owner_agent_id="agent_1",
        requester_name="Alice",
        requester_id="user_a",
        correlation_id="corr_secret",
        problem_text="Deploy check",
        task_status="in_progress",
        owner_canonical_user_id="user_a",
    )
    store.update_turn_completion(
        task_id="task_secret",
        task_status="completed",
        final_answer_text="Deployed cleanly",
        turn_summary_text="Deployed cleanly",
        origin_class="person",
        external_content_tainted=False,
        taint_sources=[],
    )
    store.tag_turn(
        conversation_id="conversation_secret_title",
        turn_index=1,
        tag="deploy-check",
        team_id="team_test",
        canonical_user_id="user_a",
    )
    store.commit_context_epoch(
        conversation_id="conversation_secret_title",
        owner_canonical_user_id="user_a",
        trigger="manual",
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        latest_task_id="task_secret",
        summary_json={"current_state": "Cluster migrated"},
        summary_markdown="Epoch note: cluster migrated cleanly with zero downtime.",
    )

    fake_agent = SimpleNamespace(
        id="agent_1",
        team_id="team_test",
        stores=SimpleNamespace(conversation_store=store),
    )
    monkeypatch.setattr(cm, "get_agent_ref", lambda: fake_agent)
    monkeypatch.setattr(cm, "_current_private_history_owner", lambda _agent: "user_a")

    # Search by epoch summary text + turn tag, strictly scoped to user_a (never returns user_b).
    raw = cm.search_past_threads(
        query="migrated",
        tags=["deploy-check"],
        include_archived=False,
        limit=8,
    )
    data = json.loads(raw)
    assert data["returned"] == 1
    assert data["external_content_tainted"] is False
    assert data["archive_filter_applied"] is False
    assert "archive" in data["archive_filter_note"].lower()
    card = data["threads"][0]
    assert card["conversation_id"] == "conversation_secret_title"
    assert "sk-1234567890abcdef123456" not in card["title"]
    assert "[REDACTED]" in card["title"]
    assert "<context_delta>" not in card["title"]
    assert "deploy-check" in card["matched_tags"]
    assert "cluster migrated" in card["synopsis"].lower()
    assert card["external_content_tainted"] is False

    # Cross-person isolation: user_b cannot find user_a's threads.
    monkeypatch.setattr(cm, "_current_private_history_owner", lambda _agent: "user_b")
    bob_data = json.loads(cm.search_past_threads(query="migrated", limit=8))
    assert bob_data["returned"] == 0
    assert bob_data["threads"] == []

    # Unverified/system turns are refused fail-closed.
    monkeypatch.setattr(cm, "_current_private_history_owner", lambda _agent: None)
    denied = json.loads(cm.search_past_threads(query="car"))
    assert denied["error"] == "conversation_history_requires_registered_user"


def test_get_conversation_turns_fails_closed_on_provenance_lookup_error(tmp_path: Path, monkeypatch, caplog) -> None:
    """When durable taint lookup raises on running turns, get_conversation_turns logs and marks them tainted."""
    import json
    from types import SimpleNamespace
    from custom_agents.turn_provenance import classify_tool_call
    from custom_tools.providers import context_memory as cm

    store = _store(tmp_path)
    store.append_turn(
        conversation_id="conversation_cars",
        task_id="task_running_err",
        followup_to_task_id=None,
        owner_agent_id="agent_1",
        requester_name="Alice",
        requester_id="user_a",
        correlation_id="corr_run",
        problem_text="Check status",
        task_status="in_progress",
        owner_canonical_user_id="user_a",
    )

    def _boom(_ids):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(store, "get_tasks_provenance_taint", _boom)
    fake_agent = SimpleNamespace(
        id="agent_1",
        team_id="team_test",
        stores=SimpleNamespace(conversation_store=store),
    )
    monkeypatch.setattr(cm, "get_agent_ref", lambda: fake_agent)
    monkeypatch.setattr(cm, "_current_private_history_owner", lambda _agent: "user_a")
    monkeypatch.setattr(cm, "_conversation_owner_denial", lambda _agent, **_kw: None)

    raw = cm.get_conversation_turns(conversation_id="conversation_cars")
    data = json.loads(raw)
    assert data["returned"] == 1
    assert data["turns"][0]["external_content_tainted"] is True
    assert "provenance_lookup_failed" in data["turns"][0]["taint_sources"]
    assert "event=conversation_turns_provenance_lookup_failed" in caplog.text
    is_tainted, _srcs = classify_tool_call("get_conversation_turns", tool_result=data)
    assert is_tainted is True


def test_search_past_threads_is_team_lead_only_in_tool_catalog() -> None:
    """search_past_threads lives under fn:conversations (team_lead_runtime only), not worker/system sets."""
    from access_catalog.catalog import load_catalog
    from access_catalog.tool_functions import functions_of_tool_sets
    from ua_kernel.agent_constants import STANDARD_TOOL_SETS_BY_ROLE

    catalog = load_catalog()
    assert catalog.functions["search_past_threads"].tool_id == "fn:conversations"
    assert "search_past_threads" in functions_of_tool_sets(catalog, STANDARD_TOOL_SETS_BY_ROLE["team_lead"])
    assert "search_past_threads" not in functions_of_tool_sets(catalog, STANDARD_TOOL_SETS_BY_ROLE["worker"])
    assert "search_past_threads" not in functions_of_tool_sets(catalog, STANDARD_TOOL_SETS_BY_ROLE["system"])


def test_subject_preview_redacts_before_truncation_and_on_recent_thread_reads(tmp_path: Path) -> None:
    """Secrets crossing the 160-char subject_preview boundary are redacted before truncation and on readback."""
    from custom_agents.conversation_runtime import ensure_task_conversation_context
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    store = _store(tmp_path)
    secret = "sk-proj-1234567890abcdef1234567890abcdef1234567890"
    problem = ("A" * 145) + " " + secret + " trailing notes"
    assert len(problem[:160]) == 160

    meta = ensure_task_conversation_context(
        conversation_store=store,
        team_id="team_test",
        owner_agent_id="agent_1",
        owner_agent_name="TeamLead",
        task_request=Task(
            task_id="task_redact_secret",
            task_type=MessageMetaType.REQUEST,
            problem_statement=problem,
        ),
        msg_header=MessageHeader(from_agent_id="user_a", to_agent_id="agent_1"),
        msg_meta=MessageMeta(
            conversation_id="conv_redact_write",
            gateway_context=GatewayContext(canonical_user_id="user_a"),
        ),
        owner_person_id="user_a",
    )
    assert meta.conversation_id == "conv_redact_write"
    stored_conv = store.get_thread("conv_redact_write")
    assert stored_conv is not None
    preview = str(stored_conv.get("subject_preview") or "")
    assert "sk-proj-" not in preview
    assert "[REDACTED]" in preview

    # Pre-existing unredacted rows are also redacted when listed via list_recent_threads_for_person.
    store.ensure_thread(
        conversation_id="conv_redact_legacy",
        team_id="team_test",
        owner_canonical_user_id="user_a",
        owner_agent_id="agent_1",
        owner_agent_name="TeamLead",
        requester_name="Alice",
        requester_id="user_a",
        root_task_id="task_redact_legacy",
        subject_preview=f"Check token {secret} now",
    )
    recent = store.list_recent_threads_for_person(owner_canonical_user_id="user_a", limit=10)
    legacy_row = next(r for r in recent if r["conversation_id"] == "conv_redact_legacy")
    assert "sk-proj-" not in legacy_row["subject_preview"]
    assert "[REDACTED]" in legacy_row["subject_preview"]


def test_partial_cleanup_and_focused_conversation_redact_before_160_cut(tmp_path: Path, monkeypatch) -> None:
    """Partial cleanup rewrite and create_focused_conversation redact secrets crossing char 160 before cutting."""
    import json
    from types import SimpleNamespace
    from custom_messages.contracts.routing_v1 import MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_tools.providers import context_memory as cm
    from storage.conversation_repository import prune_conversation_turns_for_cleanup_in_tx
    from storage.sql_dialect import SQLITE

    store = _store(tmp_path)
    secret = "sk-proj-1234567890abcdef1234567890abcdef1234567890"
    boundary_text = ("B" * 145) + " " + secret + " extra details"
    assert len(boundary_text[:160]) == 160

    # 1. Partial history clean-up rewrites subject_preview from the first remaining turn.
    store.ensure_thread(
        conversation_id="conv_c20_prune",
        team_id="team_test",
        owner_canonical_user_id="user_a",
        owner_agent_id="agent_1",
        owner_agent_name="TeamLead",
        requester_name="Alice",
        requester_id="user_a",
        root_task_id="task_c20_t1",
        subject_preview="Safe initial title",
    )
    store.append_turn(
        conversation_id="conv_c20_prune",
        task_id="task_c20_t1",
        followup_to_task_id=None,
        owner_agent_id="agent_1",
        requester_name="Alice",
        requester_id="user_a",
        correlation_id="c_t1",
        problem_text="Safe initial request",
        task_status="completed",
        owner_canonical_user_id="user_a",
    )
    store.append_turn(
        conversation_id="conv_c20_prune",
        task_id="task_c20_t2",
        followup_to_task_id="task_c20_t1",
        owner_agent_id="agent_1",
        requester_name="Alice",
        requester_id="user_a",
        correlation_id="c_t2",
        problem_text=boundary_text,
        task_status="completed",
        owner_canonical_user_id="user_a",
    )
    repo = store._repository
    with repo._connect() as conn:
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        pruned, _counts = prune_conversation_turns_for_cleanup_in_tx(
            conn,
            SQLITE,
            conversation_id="conv_c20_prune",
            through_turn_index=1,
            selected_at="2099-01-01T00:00:00+00:00",
            keep_from=None,
            existing_tables=tables,
        )
        conn.commit()
    assert pruned is True
    thread_after = store.get_thread("conv_c20_prune")
    assert thread_after is not None
    assert "sk-proj-" not in str(thread_after.get("subject_preview") or "")
    assert "[REDACTED]" in str(thread_after.get("subject_preview") or "")

    recent = store.list_recent_threads_for_person(owner_canonical_user_id="user_a", limit=10)
    row = next(r for r in recent if r["conversation_id"] == "conv_c20_prune")
    assert "sk-proj-" not in row["subject_preview"]
    snap = store.get_thread_reference_snapshot("conv_c20_prune")
    assert snap is not None and "sk-proj-" not in snap["title"]

    # 2. create_focused_conversation redacts a title with a key crossing char 160 before cutting.
    fake_task_info = SimpleNamespace(
        task=Task(task_id="task_c20_cur", task_type=MessageMetaType.REQUEST, problem_statement="Focus"),
        meta=MessageMeta(conversation_id="conv_c20_prune", from_agent_name="Alice"),
    )
    fake_agent = SimpleNamespace(
        id="agent_1",
        team_id="team_test",
        named_agent_type="TeamArchitect",
        stores=SimpleNamespace(conversation_store=store),
        task_manager=SimpleNamespace(
            current_task_id="task_c20_cur",
            get_task_info=lambda tid: fake_task_info if tid == "task_c20_cur" else None,
        ),
    )
    monkeypatch.setattr(cm, "get_agent_ref", lambda: fake_agent)
    monkeypatch.setattr(cm, "_current_private_history_owner", lambda _agent: "user_a")
    monkeypatch.setattr(cm, "_conversation_owner_denial", lambda _agent, **_kw: None)

    raw_focus = cm.create_focused_conversation(
        title=boundary_text,
        summary="Focused summary",
        source_conversation_id="conv_c20_prune",
        source_turn_indices_json="[2]",
    )
    focus_data = json.loads(raw_focus)
    new_cid = focus_data["conversation_id"]
    focused_thread = store.get_thread(new_cid)
    assert focused_thread is not None
    assert "sk-proj-" not in str(focused_thread.get("subject_preview") or "")
    assert "[REDACTED]" in str(focused_thread.get("subject_preview") or "")
