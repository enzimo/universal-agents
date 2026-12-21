"""Tests for coding workload profile auto-selection, overrides, and MemReview exclusion."""

from __future__ import annotations

from pathlib import Path
import pytest

from config_loader import Config, load_config, resolve_agent_type_settings
from custom_agents.agent_catalog import load_agent_catalog
from custom_agents.coding_workload_profile import (
    coding_specialist_reason,
    is_coding_specialist,
    is_coding_worker_for_memory_review,
    resolve_effective_workload_profile,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.memory_review_runtime import (
    enqueue_conversation_window_review_job,
    enqueue_pre_compaction_review_job,
)
from custom_agents.memory_review_store import MemoryReviewStore
from custom_agents.strands_team import _resolve_agent_workload_profile
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from storage.config import resolve_storage_settings

TEAM = "team_coding_profile"
ALICE = "usr_alice"


def _storage_settings(tmp_path: Path, name: str = "coding.db"):
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


def test_code_writing_agent_bundle_declares_coding_workload_profile() -> None:
    catalog = load_agent_catalog()
    code_def = catalog.agent_types["CodeWritingAgent"]
    assert code_def.workload_profile == "coding"
    assert code_def.to_runtime_config()["agent_definition_workload_profile"] == "coding"
    assert catalog.agent_types["TeamArchitect"].workload_profile is None


def test_coding_specialist_detection_uses_definition_and_avoids_name_misfires() -> None:
    assert is_coding_specialist("CodeWritingAgent") is True
    assert is_coding_specialist("CustomCoder", agent_definition_workload_profile="coding") is True
    assert is_coding_specialist("CodeWritingAgent", is_team_lead=True) is False
    # Generated non-coding agents with similar names must NOT misfire as coding specialists.
    assert is_coding_specialist("DeveloperRelationsAgent") is False
    assert is_coding_specialist("CodeWritingAgent", agent_definition_workload_profile="chat") is False


def test_instance_config_end_to_end_workload_profile_resolution_and_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CONTEXT_COMPACTION_WORKLOAD_PROFILE", raising=False)
    catalog = load_agent_catalog()
    code_runtime = catalog.agent_types["CodeWritingAgent"].to_runtime_config()
    lead_runtime = catalog.agent_types["TeamArchitect"].to_runtime_config()

    # 1. Default instance_config (team default 'chat'): CodeWritingAgent gets 'coding', TeamArchitect gets 'chat'.
    default_cfg = Config()
    resolved_code = {
        **resolve_agent_type_settings(default_cfg, "CodeWritingAgent"),
        **code_runtime,
        "named_agent_type": "CodeWritingAgent",
        "is_team_lead": False,
    }
    resolved_lead = {
        **resolve_agent_type_settings(default_cfg, "TeamArchitect"),
        **lead_runtime,
        "named_agent_type": "TeamArchitect",
        "is_team_lead": True,
    }
    resolved_devrel = {
        **resolve_agent_type_settings(default_cfg, "DeveloperRelationsAgent"),
        "named_agent_type": "DeveloperRelationsAgent",
        "is_team_lead": False,
        "agent_definition_workload_profile": None,
    }
    assert _resolve_agent_workload_profile(resolved_code) == "coding"
    assert _resolve_agent_workload_profile(resolved_lead) == "chat"
    assert _resolve_agent_workload_profile(resolved_devrel) == "chat"

    # 2. Explicit per-agent opt-out in instance_config overrides CodeWritingAgent back to 'chat'.
    opt_out_cfg = Config(
        {
            "agent_types": {
                "CodeWritingAgent": {
                    "agent": {
                        "conversation_compactor": {
                            "options": {"workload_profile": "chat"},
                        }
                    }
                }
            }
        }
    )
    resolved_opt_out = {
        **resolve_agent_type_settings(opt_out_cfg, "CodeWritingAgent"),
        **code_runtime,
        "named_agent_type": "CodeWritingAgent",
        "is_team_lead": False,
    }
    assert resolved_opt_out["context_compaction_workload_profile_explicit"] is True
    assert _resolve_agent_workload_profile(resolved_opt_out) == "chat"

    # 3. Non-default team-wide setting ('objective') applies unless overridden per agent.
    objective_cfg = Config(
        {
            "agent": {
                "conversation_compactor": {
                    "options": {"workload_profile": "objective"},
                }
            }
        }
    )
    resolved_obj_code = {
        **resolve_agent_type_settings(objective_cfg, "CodeWritingAgent"),
        **code_runtime,
        "named_agent_type": "CodeWritingAgent",
        "is_team_lead": False,
    }
    assert _resolve_agent_workload_profile(resolved_obj_code) == "objective"

    # 4. Explicit environment variable overrides CodeWritingAgent back to 'chat' through load_config.
    monkeypatch.setenv("CONTEXT_COMPACTION_WORKLOAD_PROFILE", "chat")
    env_cfg = load_config(config_path=None)
    resolved_env_code = {
        **resolve_agent_type_settings(env_cfg, "CodeWritingAgent"),
        **code_runtime,
        "named_agent_type": "CodeWritingAgent",
        "is_team_lead": False,
    }
    assert resolved_env_code["context_compaction_workload_profile_explicit"] is True
    assert _resolve_agent_workload_profile(resolved_env_code) == "chat"


def test_resolve_effective_workload_profile_precedence() -> None:
    assert (
        resolve_effective_workload_profile(
            "chat",
            named_agent_type="CodeWritingAgent",
            is_team_lead=False,
            explicit_override=False,
        )
        == "coding"
    )
    assert (
        resolve_effective_workload_profile(
            "chat",
            named_agent_type="CodeWritingAgent",
            is_team_lead=False,
            explicit_override=True,
        )
        == "chat"
    )
    assert (
        resolve_effective_workload_profile(
            "chat",
            named_agent_type="CustomBuilder",
            is_team_lead=False,
            explicit_override=False,
            agent_definition_workload_profile="coding",
        )
        == "coding"
    )


def test_memory_review_skips_coding_worker_turns_but_keeps_team_lead_and_other_agents(tmp_path: Path) -> None:
    settings = _storage_settings(tmp_path, "memrev_coding.db")
    db_path = str(tmp_path / "memrev_coding.db")
    conv_store = ConversationStore(
        db_path=db_path,
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    review_store = MemoryReviewStore(db_path=db_path, storage_settings=settings)
    memory_config = {
        "review": {"enabled": True, "periodic_turn_interval": 1, "explicit_cue_immediate": True},
        "coremem": {"enabled": True, "automatic_creation_enabled": True},
        "usermem": {"enabled": True, "automatic_creation_enabled": True},
    }

    def _seed_thread(conv_id: str, task_id: str, owner_agent_id: str) -> dict:
        conv_store.ensure_thread(
            conversation_id=conv_id,
            team_id=TEAM,
            owner_canonical_user_id=ALICE,
            owner_agent_id=owner_agent_id,
            owner_agent_name=owner_agent_id,
            requester_name=ALICE,
            requester_id=ALICE,
            root_task_id=task_id,
        )
        conv_store.append_turn(
            conversation_id=conv_id,
            task_id=task_id,
            followup_to_task_id=None,
            owner_agent_id=owner_agent_id,
            requester_name=ALICE,
            requester_id=ALICE,
            correlation_id=f"corr_{task_id}",
            problem_text="Please remember I prefer pytest with -q for verification.",
            task_status="completed",
            owner_canonical_user_id=ALICE,
        )
        return conv_store.get_thread(conv_id)

    # 1. Pre-compaction review skips CodeWritingAgent and custom coding specialists (definition workload_profile='coding').
    code_thread = _seed_thread("conv_code_pre", "task_code_pre", "coder_1")
    code_turns = conv_store.get_conversation_turns(conversation_id="conv_code_pre", limit=10)
    assert coding_specialist_reason("CodeWritingAgent", agent_definition_workload_profile="coding") == "definition_declares_coding"
    assert coding_specialist_reason("CodeWritingAgent") == "coding_specialist_type"
    assert coding_specialist_reason("ResearchComparisonAgent") is None
    assert (
        enqueue_pre_compaction_review_job(
            memory_review_store=review_store,
            conversation_store=conv_store,
            team_id=TEAM,
            named_agent_type="CodeWritingAgent",
            agent_id="coder_1",
            is_team_lead=False,
            agent_definition_workload_profile="coding",
            thread=code_thread,
            turns_to_compact=code_turns,
            memory_config=memory_config,
        )
        is None
    )
    assert (
        enqueue_pre_compaction_review_job(
            memory_review_store=review_store,
            conversation_store=conv_store,
            team_id=TEAM,
            named_agent_type="CustomCodingSpecialist",
            agent_id="coder_2",
            is_team_lead=False,
            agent_definition_workload_profile="coding",
            thread=code_thread,
            turns_to_compact=code_turns,
            memory_config=memory_config,
        )
        is None
    )

    # Non-coding worker still queues pre-compaction review even when a team-wide coding compactor is configured.
    non_coding_thread = _seed_thread("conv_research_pre", "task_research_pre", "researcher_1")
    non_coding_turns = conv_store.get_conversation_turns(conversation_id="conv_research_pre", limit=10)
    non_coding_job = enqueue_pre_compaction_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="ResearchComparisonAgent",
        agent_id="researcher_1",
        is_team_lead=False,
        agent_definition_workload_profile=None,
        thread=non_coding_thread,
        turns_to_compact=non_coding_turns,
        memory_config=memory_config,
    )
    assert non_coding_job is not None

    # 2. Pre-compaction review STILL enqueues for person-facing TeamLead turns.
    lead_thread = _seed_thread("conv_lead_pre", "task_lead_pre", "lead_1")
    lead_turns = conv_store.get_conversation_turns(conversation_id="conv_lead_pre", limit=10)
    lead_pre_job = enqueue_pre_compaction_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        thread=lead_thread,
        turns_to_compact=lead_turns,
        memory_config=memory_config,
    )
    assert lead_pre_job is not None

    # 3. Post-turn review skips direct coding worker turns, keeps TeamLead turns, and does not blank-skip non-coding workers.
    assert is_coding_worker_for_memory_review(named_agent_type="ResearchComparisonAgent", is_team_lead=False) is False
    code_post_thread = _seed_thread("conv_code_post", "task_code_post", "coder_1")
    assert code_post_thread is not None
    meta_code = MessageMeta(
        conversation_id="conv_code_post",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ALICE),
    )
    assert (
        enqueue_conversation_window_review_job(
            memory_review_store=review_store,
            conversation_store=conv_store,
            team_id=TEAM,
            named_agent_type="CodeWritingAgent",
            agent_id="coder_1",
            is_team_lead=False,
            task=Task(task_id="task_code_post", problem_statement="Please remember to run pytest.", task_type=MessageMetaType.REQUEST),
            msg_meta=meta_code,
            canonical_user_id=ALICE,
            task_status="completed",
            memory_config=memory_config,
            trigger="turn_cadence",
        )
        is None
    )

    lead_post_thread = _seed_thread("conv_lead_post", "task_lead_post", "lead_1")
    assert lead_post_thread is not None
    meta_lead = MessageMeta(
        conversation_id="conv_lead_post",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ALICE),
    )
    lead_post_job = enqueue_conversation_window_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=Task(task_id="task_lead_post", problem_statement="Please remember I prefer concise updates.", task_type=MessageMetaType.REQUEST),
        msg_meta=meta_lead,
        canonical_user_id=ALICE,
        task_status="completed",
        memory_config=memory_config,
        trigger="turn_cadence",
    )
    assert lead_post_job is not None


def _write_git_index_v2(index_path: Path, entries: list[tuple[str, int, int]]) -> None:
    """Write a minimal valid git index v2 file with ``(rel_path, mtime_sec, file_size)`` entries."""
    import struct

    chunks = [struct.pack(">4sII", b"DIRC", 2, len(entries))]
    for rel_path, mtime_sec, file_size in entries:
        path_bytes = rel_path.encode("utf-8")
        flags = min(len(path_bytes), 0x0FFF)
        header = struct.pack(
            ">10I20sH",
            0,
            0,
            mtime_sec,
            0,
            0,
            0,
            0o100644,
            0,
            0,
            file_size,
            b"\x11" * 20,
            flags,
        )
        raw_entry = header + path_bytes + b"\x00"
        pad = (8 - (len(raw_entry) % 8)) % 8
        chunks.append(raw_entry + (b"\x00" * pad))
    index_path.write_bytes(b"".join(chunks))


def test_coding_brief_reads_git_index_worktree_task_edits_and_verifications(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    import struct

    from custom_agents.context_engine.coding_brief import (
        MAX_CHANGED_FILES,
        build_coding_workspace_state,
        render_coding_workspace_brief,
    )
    from custom_agents.turn_work_notes import TURN_WORK_EVENT, tool_calls_from_messages
    from custom_messages.contracts.task_v1 import TaskHistoryEntry
    from ua_kernel.instance_layout import workspace_scope

    # 1. Standard git repository inside verified WorkspaceScope.
    ws_root = tmp_path / "workspaces"
    scope = workspace_scope(ws_root, ALICE)
    repo_home = scope.home
    git_dir = repo_home / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/feat/clean-branch\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "feat").mkdir(parents=True, exist_ok=True)
    (git_dir / "refs" / "heads" / "feat" / "clean-branch").write_text(
        "abcdef1234567890abcdef1234567890abcdef12\n", encoding="utf-8"
    )
    tracked_clean = repo_home / "clean.py"
    tracked_clean.write_text("print('ok')\n", encoding="utf-8")
    clean_st = tracked_clean.stat()
    tracked_dirty = repo_home / "dirty.py"
    tracked_dirty.write_text("print('modified now')\n", encoding="utf-8")
    _write_git_index_v2(
        git_dir / "index",
        [
            ("clean.py", int(clean_st.st_mtime), int(clean_st.st_size)),
            ("dirty.py", 1000, 5),
        ],
    )

    # Capture shell verification result_preview through tool_calls_from_messages.
    recorded_calls = tool_calls_from_messages(
        [
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "call_write_1",
                            "name": "file_write",
                            "input": {"path": "src/app.py", "content": "x = 1"},
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "call_test_1",
                            "name": "shell",
                            "input": {"command": "pytest -q tests/test_app.py"},
                        }
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"toolResult": {"toolUseId": "call_write_1", "status": "success", "content": [{"text": "ok"}]}},
                    {
                        "toolResult": {
                            "toolUseId": "call_test_1",
                            "status": "success",
                            "content": [{"text": "collecting...\n12 passed in 0.42s\n"}],
                        }
                    },
                ],
            },
        ]
    )
    # Add >MAX_CHANGED_FILES edits to verify deterministic capping.
    many_edit_calls = [
        {"tool": "file_write", "input": f'{{"path": "mod_{i}.py"}}', "status": "success"}
        for i in range(MAX_CHANGED_FILES + 3)
    ]
    task = Task(
        task_id="t_code_1",
        problem_statement="Implement feature",
        task_type=MessageMetaType.REQUEST,
        execution_history=[
            TaskHistoryEntry(
                summary="Earlier coding turn",
                details={"event": TURN_WORK_EVENT, "tool_calls": [*many_edit_calls, *recorded_calls]},
            )
        ],
    )

    state = build_coding_workspace_state(scope=scope, task=task)
    assert state.branch == "feat/clean-branch"
    assert state.head_sha == "abcdef123456"
    assert state.index_modified_files == ("dirty.py",)
    assert len(state.task_changed_files) == MAX_CHANGED_FILES
    assert state.task_changed_overflow == 4
    assert len(state.verifications) == 1
    assert state.verifications[0].command == "pytest -q tests/test_app.py"
    assert state.verifications[0].status == "success"
    assert "12 passed" in state.verifications[0].result_preview

    rendered, est_tokens = render_coding_workspace_brief(state, max_tokens=240)
    assert "<<<BEGIN CODING WORKSPACE STATE>>>" in rendered
    assert "Git: feat/clean-branch @ abcdef123456" in rendered
    assert "Task edited files:" in rendered
    assert "(+4 more)" in rendered
    assert "Modified since last index: dirty.py" in rendered
    assert "pytest -q tests/test_app.py" in rendered
    assert est_tokens <= 240

    # 2. Index v4 is skipped cleanly with a logged event.
    (git_dir / "index").write_bytes(struct.pack(">4sII", b"DIRC", 4, 0))
    caplog.clear()
    with caplog.at_level(logging.INFO):
        v4_state = build_coding_workspace_state(scope=scope, task=None)
    assert v4_state.branch == "feat/clean-branch"
    assert v4_state.index_modified_files == ()
    assert "event=coding_brief_git_index_unsupported_version" in caplog.text

    # 3. Worktree checkout inside WorkspaceScope resolves commondir and packed-refs.
    main_git = ws_root / "agents" / "main-repo" / ".git"
    wt_gitdir = main_git / "worktrees" / "wt1"
    wt_gitdir.mkdir(parents=True)
    (main_git / "packed-refs").write_text(
        "# pack-refs\n9988776655443322110099887766554433221100 refs/heads/wt-branch\n",
        encoding="utf-8",
    )
    (wt_gitdir / "HEAD").write_text("ref: refs/heads/wt-branch\n", encoding="utf-8")
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt_scope = workspace_scope(ws_root, "wt_user")
    wt_home = wt_scope.home
    wt_home.mkdir(parents=True, exist_ok=True)
    (wt_home / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    wt_state = build_coding_workspace_state(scope=wt_scope, task=None)
    assert wt_state.branch == "wt-branch"
    assert wt_state.head_sha == "998877665544"

    # 4. Worktree gitdir OUTSIDE WorkspaceScope is refused and logged cleanly.
    outside_git = tmp_path / "outside_host_repo" / ".git"
    outside_git.mkdir(parents=True)
    (outside_git / "HEAD").write_text("ref: refs/heads/secret-branch\n", encoding="utf-8")
    escaped_scope = workspace_scope(ws_root, "escaped_user")
    escaped_home = escaped_scope.home
    escaped_home.mkdir(parents=True, exist_ok=True)
    (escaped_home / ".git").write_text(f"gitdir: {outside_git}\n", encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        escaped_state = build_coding_workspace_state(scope=escaped_scope, task=None)
    assert escaped_state.branch is None
    assert escaped_state.git_skipped_reason == "gitdir_outside_scope"
    assert "event=coding_brief_gitdir_outside_scope" in caplog.text


def test_context_engine_injects_coding_brief_in_layer4_on_delegated_coding_turns(tmp_path: Path) -> None:
    import logging
    from types import SimpleNamespace

    from custom_agents.context_engine.base import ContextAssemblyRequest
    from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
    from custom_agents.turn_work_notes import TURN_WORK_EVENT
    from custom_messages.contracts.routing_v1 import MessageHeader
    from custom_messages.contracts.task_v1 import TaskHistoryEntry

    ws_dir = tmp_path / "ws"
    user_home = ws_dir / "users" / ALICE
    git_dir = user_home / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/fix/auth\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "fix").mkdir(parents=True, exist_ok=True)
    (git_dir / "refs" / "heads" / "fix" / "auth").write_text(
        "1234567890abcdef1234567890abcdef12345678\n", encoding="utf-8"
    )

    delegated_task = Task(
        task_id="sub_code_42",
        parent_task_id="root_lead_1",
        problem_statement="Fix auth token validation",
        task_type=MessageMetaType.REQUEST,
        execution_history=[
            TaskHistoryEntry(
                summary="Ran pytest",
                details={
                    "event": TURN_WORK_EVENT,
                    "tool_calls": [
                        {
                            "tool": "shell",
                            "input": '{"command": "pytest -q tests/test_auth.py"}',
                            "status": "success",
                            "result_preview": "5 passed in 0.12s",
                        }
                    ],
                },
            )
        ],
    )
    fake_tm = SimpleNamespace(
        get_task=lambda tid: delegated_task if tid == "sub_code_42" else None,
        get_task_info=lambda _tid: None,
        render_earlier_turn_work_markdown=lambda _tid: "",
        render_execution_digest_markdown=lambda **_kw: "",
        summarize_task_history_markdown=lambda **_kw: "",
        render_task_query_history_markdown=lambda *_a, **_kw: "",
    )
    adapters = ContextEngineAdapters(
        build_request_time_context=lambda _m: "",
        build_request_conversation_context=lambda _m, _t: "",
        build_team_routing_prompt_context=lambda: "",
        verified_person_of=lambda _m: ALICE,
    )
    fake_model = SimpleNamespace(
        count_tokens=lambda messages=None, **_kw: max(1, len(str(messages or "")) // 4)
    )
    coding_engine = DefaultContextEngine(
        agent_id="coder_1",
        logger=logging.getLogger("test_coding_ce"),
        task_manager=fake_tm,
        conversation_store=None,
        conversation_compactor=None,
        system_prompt="CodeWritingAgent prompt",
        model=fake_model,
        workspace_dir=str(ws_dir),
        is_team_lead=False,
        named_agent_type="CodeWritingAgent",
        team_id=TEAM,
        workload_profile="coding",
        adapters=adapters,
    )
    chat_engine = DefaultContextEngine(
        agent_id="chat_1",
        logger=logging.getLogger("test_chat_ce"),
        task_manager=fake_tm,
        conversation_store=None,
        conversation_compactor=None,
        system_prompt="Chat prompt",
        model=fake_model,
        workspace_dir=str(ws_dir),
        is_team_lead=False,
        named_agent_type="ResearchComparisonAgent",
        team_id=TEAM,
        workload_profile="chat",
        adapters=adapters,
    )
    meta = MessageMeta(conversation_id="conv_c1")
    req = ContextAssemblyRequest(
        incoming_content=delegated_task,
        incoming_header=MessageHeader(
            message_id="m_1",
            from_agent_id="lead_1",
            response_routing_key="lead_1",
            timestamp="2026-01-01T00:00:00+00:00",
        ),
        incoming_meta=meta,
        identity_meta=meta,
        incoming_message_json="{}",
        execution_task_id="sub_code_42",
    )

    coding_asm = coding_engine.assemble(req)
    assert "CODING WORKSPACE STATE" in coding_asm.dynamic_prompt
    assert "Git: fix/auth @ 1234567890ab" in coding_asm.dynamic_prompt
    assert "pytest -q tests/test_auth.py" in coding_asm.dynamic_prompt
    assert "CODING WORKSPACE STATE" not in coding_asm.stable_prompt
    assert "active_working_brief" in [s.name for s in coding_asm.sections]

    chat_asm = chat_engine.assemble(req)
    assert "CODING WORKSPACE STATE" not in chat_asm.dynamic_prompt


def test_coding_brief_captures_realistic_long_edits_real_shell_output_late_runs_and_subfolder_repo(
    tmp_path: Path,
) -> None:
    import json

    from custom_agents.context_engine.coding_brief import (
        build_coding_workspace_state,
        render_coding_workspace_brief,
    )
    from custom_agents.turn_work_notes import (
        MAX_TOOL_CALLS_PER_NOTE,
        note_details,
        tool_calls_from_messages,
    )
    from custom_messages.contracts.task_v1 import TaskHistoryEntry
    from custom_tools.non_interactive_shell import _format_tool_content
    from ua_kernel.instance_layout import workspace_scope

    # Repository sits in a subfolder users/alice/projects/app/.git (not directly at users/alice/.git).
    ws_root = tmp_path / "workspaces"
    scope = workspace_scope(ws_root, ALICE)
    app_repo = scope.home / "projects" / "app"
    git_dir = app_repo / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/feat/subfolder-repo\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "feat").mkdir(parents=True, exist_ok=True)
    (git_dir / "refs" / "heads" / "feat" / "subfolder-repo").write_text(
        "deadbeef1234567890abcdef1234567890abcdef\n", encoding="utf-8"
    )

    long_code = "def validate_token(raw: str) -> bool:\n" + ("    # detailed implementation comment\n" * 15) + "    return bool(raw)\n"
    assert len(long_code) > 400

    pass_status, pass_content = _format_tool_content(
        [
            {
                "command": "pytest -q tests/test_auth.py",
                "executed_command": "pytest -q tests/test_auth.py",
                "status": "success",
                "exit_code": 0,
                "output": "......\n12 passed in 0.42s\n",
                "error": "",
            }
        ]
    )
    fail_status, fail_content = _format_tool_content(
        [
            {
                "command": "pytest -q tests/test_auth.py",
                "executed_command": "pytest -q tests/test_auth.py",
                "status": "error",
                "exit_code": 1,
                "output": "F.....\nFAILED tests/test_auth.py::test_expired_token\n1 failed, 5 passed in 0.31s\n",
                "error": "",
            }
        ]
    )

    # Build a long coding turn with >MAX_TOOL_CALLS_PER_NOTE calls so the final verification
    # falls past index 40, plus realistic >400-char file_write & python_env write_file inputs
    # and a list-form shell command targeting the subfolder repository.
    messages: list[dict] = []
    for idx in range(MAX_TOOL_CALLS_PER_NOTE + 2):
        cid = f"read_{idx}"
        messages.append(
            {
                "role": "assistant",
                "content": [{"toolUse": {"toolUseId": cid, "name": "file_read", "input": {"path": f"projects/app/f{idx}.py"}}}],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [{"toolResult": {"toolUseId": cid, "status": "success", "content": [{"text": "ok"}]}}],
            }
        )

    messages.extend(
        [
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "fw_long",
                            "name": "file_write",
                            "input": {"content": long_code, "path": "projects/app/src/auth.py"},
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "py_write_named",
                            "name": "python_env",
                            "input": {
                                "action": "write_file",
                                "env_name": "analysis",
                                "content": long_code,
                                "path": "src/helper.py",
                            },
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "py_write_default",
                            "name": "python_env",
                            "input": {
                                "action": "write_file",
                                "content": long_code,
                                "path": "src/scratch.py",
                            },
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "shell_list_pass",
                            "name": "shell",
                            "input": {
                                "command": [{"command": "pytest -q tests/test_auth.py", "work_dir": str(app_repo)}],
                            },
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "shell_list_fail",
                            "name": "shell",
                            "input": {
                                "command": ["pytest -q tests/test_auth.py"],
                                "work_dir": str(app_repo / "src"),
                            },
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "shell_git_status_after_tests",
                            "name": "shell",
                            "input": {"command": "git status --short", "work_dir": str(app_repo)},
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "shell_git_diff_after_tests",
                            "name": "shell",
                            "input": {"command": "git diff --stat", "work_dir": str(app_repo)},
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "py_run_check",
                            "name": "python_env",
                            "input": {"action": "run", "command": "pytest -q tests/test_helper.py", "work_dir": "src"},
                        }
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"toolResult": {"toolUseId": "fw_long", "status": "success", "content": [{"text": "written"}]}},
                    {"toolResult": {"toolUseId": "py_write_named", "status": "success", "content": [{"text": "written"}]}},
                    {"toolResult": {"toolUseId": "py_write_default", "status": "success", "content": [{"text": "written"}]}},
                    {"toolResult": {"toolUseId": "shell_list_pass", "status": pass_status, "content": pass_content}},
                    {"toolResult": {"toolUseId": "shell_list_fail", "status": fail_status, "content": fail_content}},
                    {
                        "toolResult": {
                            "toolUseId": "shell_git_status_after_tests",
                            "status": "success",
                            "content": [{"text": "M src/auth.py\n"}],
                        }
                    },
                    {
                        "toolResult": {
                            "toolUseId": "shell_git_diff_after_tests",
                            "status": "success",
                            "content": [{"text": "1 file changed\n"}],
                        }
                    },
                    {
                        "toolResult": {
                            "toolUseId": "py_run_check",
                            "status": "success",
                            "content": [
                                {"text": "Python env run completed."},
                                {
                                    "text": json.dumps(
                                        {
                                            "command_result": {
                                                "status": "success",
                                                "exit_code": 0,
                                                "output": "3 passed in 0.11s\n",
                                                "error": "",
                                            }
                                        }
                                    )
                                },
                            ],
                        }
                    },
                ],
            },
        ]
    )

    # Also seed an index-modified file inside projects/app to verify the explicit repository-folder label.
    modified_in_repo = app_repo / "src" / "auth.py"
    modified_in_repo.parent.mkdir(parents=True, exist_ok=True)
    modified_in_repo.write_text("changed = True\n", encoding="utf-8")
    _write_git_index_v2(git_dir / "index", [("src/auth.py", 1, 2)])

    calls = tool_calls_from_messages(messages)
    shell_fail_call = next(c for c in calls if c["tool"] == "shell" and c["status"] == "error")
    assert "Failed: 1" not in shell_fail_call.get("result_preview", "")
    assert "exit 1:" in shell_fail_call["result_preview"]
    assert "1 failed, 5 passed" in shell_fail_call["result_preview"]
    shell_pass_call = next(
        c
        for c in calls
        if c["tool"] == "shell"
        and c["status"] == "success"
        and "pytest" in " ".join(c.get("commands") or ())
    )
    assert "Failed: 0" not in shell_pass_call.get("result_preview", "")
    assert "exit 0: 12 passed in 0.42s" in shell_pass_call["result_preview"]

    details = note_details(tool_calls=calls, sent=[], started_wait=True, ended_by="waiting")
    assert len(details["tool_calls"]) == MAX_TOOL_CALLS_PER_NOTE
    assert details["tool_calls_not_shown"] > 0
    assert "recent_verifications" in details
    assert "trailing_edited_paths" in details
    assert "trailing_python_env_paths" in details

    task = Task(
        task_id="t_subrepo_1",
        problem_statement="Fix auth in subfolder repo",
        task_type=MessageMetaType.REQUEST,
        execution_history=[TaskHistoryEntry(summary="Long coding turn", details=details)],
    )
    state = build_coding_workspace_state(scope=scope, task=task)
    assert state.branch == "feat/subfolder-repo"
    assert state.head_sha == "deadbeef1234"
    assert state.repo_rel_path == "projects/app"
    assert "projects/app/src/auth.py" in state.task_changed_files
    assert "python_envs/analysis/src/helper.py" in state.task_changed_files
    assert "projects/app/src/helper.py" not in state.task_changed_files
    assert "src/scratch.py" in state.python_env_changed_files
    assert len(state.verifications) == 2
    assert state.verifications[0].command == "pytest -q tests/test_auth.py"
    assert "exit 1:" in state.verifications[0].result_preview
    assert state.verifications[1].tool == "python_env"
    assert "exit 0: 3 passed in 0.11s" in state.verifications[1].result_preview

    rendered, _ = render_coding_workspace_brief(state, max_tokens=320)
    assert "Git (projects/app): feat/subfolder-repo @ deadbeef1234" in rendered
    assert "projects/app/src/auth.py" in rendered
    assert "python_envs/analysis/src/helper.py" in rendered
    assert "Python env files (request default env): src/scratch.py" in rendered
    assert "Modified since last index (in projects/app): src/auth.py" in rendered
    assert "1 failed, 5 passed" in rendered

    # Failing pytest after 40 reads, followed by git status and git diff, still shows as the latest verification.
    c27_msgs: list[dict] = []
    for idx in range(MAX_TOOL_CALLS_PER_NOTE):
        cid = f"r_{idx}"
        c27_msgs.append({"role": "assistant", "content": [{"toolUse": {"toolUseId": cid, "name": "file_read", "input": {"path": f"f{idx}.py"}}}]})
        c27_msgs.append({"role": "user", "content": [{"toolResult": {"toolUseId": cid, "status": "success", "content": [{"text": "ok"}]}}]})
    c27_msgs.extend(
        [
            {
                "role": "assistant",
                "content": [
                    {"toolUse": {"toolUseId": "c27_pytest", "name": "shell", "input": {"command": "pytest -q"}}},
                    {"toolUse": {"toolUseId": "c27_status", "name": "shell", "input": {"command": "git status --short"}}},
                    {"toolUse": {"toolUseId": "c27_diff", "name": "shell", "input": {"command": "git diff --stat"}}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"toolResult": {"toolUseId": "c27_pytest", "status": fail_status, "content": fail_content}},
                    {"toolResult": {"toolUseId": "c27_status", "status": "success", "content": [{"text": "M a.py"}]}},
                    {"toolResult": {"toolUseId": "c27_diff", "status": "success", "content": [{"text": "1 file"}]}},
                ],
            },
        ]
    )
    c27_details = note_details(tool_calls=tool_calls_from_messages(c27_msgs), sent=[], started_wait=True, ended_by="waiting")
    c27_task = Task(
        task_id="t_c27",
        problem_statement="Late pytest followed by git commands",
        task_type=MessageMetaType.REQUEST,
        execution_history=[TaskHistoryEntry(summary="Turn", details=c27_details)],
    )
    c27_state = build_coding_workspace_state(scope=scope, task=c27_task)
    assert len(c27_state.verifications) == 1
    assert c27_state.verifications[0].command == "pytest -q"
    assert "exit 1:" in c27_state.verifications[0].result_preview


def test_coding_brief_index_skips_submodules_skip_worktree_abs_paths_and_notes_partial_scan(
    tmp_path: Path,
) -> None:
    import struct

    from custom_agents.context_engine.coding_brief import (
        MAX_INDEX_ENTRIES,
        build_coding_workspace_state,
        render_coding_workspace_brief,
    )
    from ua_kernel.instance_layout import workspace_scope

    ws_root = tmp_path / "workspaces"
    scope = workspace_scope(ws_root, ALICE)
    repo_home = scope.home
    git_dir = repo_home / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "main").write_text("1111222233334444555566667777888899990000\n", encoding="utf-8")

    # Build a v3 index with: submodule (mode 160000), skip-worktree (ext_flags 0x4000),
    # absolute path (/etc/passwd), and one real modified file (real.py).
    (repo_home / "submod").mkdir()
    (repo_home / "real.py").write_text("modified = True\n", encoding="utf-8")

    def _v3_entry(rel_path: str, *, mode: int, ext_flags: int = 0, mtime: int = 1, size: int = 1) -> bytes:
        path_bytes = rel_path.encode("utf-8")
        flags = min(len(path_bytes), 0x0FFF) | (0x4000 if ext_flags else 0)
        hdr = struct.pack(">10I20sH", 0, 0, mtime, 0, 0, 0, mode, 0, 0, size, b"\x22" * 20, flags)
        ext = struct.pack(">H", ext_flags) if ext_flags else b""
        raw = hdr + ext + path_bytes + b"\x00"
        pad = (8 - (len(raw) % 8)) % 8
        return raw + (b"\x00" * pad)

    entries = [
        _v3_entry("submod", mode=0o160000, size=0),
        _v3_entry("sparse/missing.py", mode=0o100644, ext_flags=0x4000),
        _v3_entry("/etc/passwd", mode=0o100644),
        _v3_entry("real.py", mode=0o100644, mtime=1, size=2),
    ]
    (git_dir / "index").write_bytes(struct.pack(">4sII", b"DIRC", 3, len(entries)) + b"".join(entries))

    state = build_coding_workspace_state(scope=scope, task=None)
    assert state.index_modified_files == ("real.py",)

    # Partial scan note when entry_count > MAX_INDEX_ENTRIES.
    total_entries = MAX_INDEX_ENTRIES + 5
    clean_file = repo_home / "clean.py"
    clean_file.write_text("ok = 1\n", encoding="utf-8")
    st = clean_file.stat()
    clean_entry = _v3_entry("clean.py", mode=0o100644, mtime=int(st.st_mtime), size=int(st.st_size))
    (git_dir / "index").write_bytes(
        struct.pack(">4sII", b"DIRC", 3, total_entries) + (clean_entry * total_entries)
    )
    partial_state = build_coding_workspace_state(scope=scope, task=None)
    assert partial_state.index_entries_scanned == MAX_INDEX_ENTRIES
    assert partial_state.index_entries_total == total_entries
    rendered, _ = render_coding_workspace_brief(partial_state, max_tokens=240)
    assert f"index checked for {MAX_INDEX_ENTRIES} of {total_entries} files" in rendered


def test_coding_brief_preserves_soft_limit_warning_headroom_and_ordinary_brief_fallback(
    tmp_path: Path,
) -> None:
    import logging
    from types import SimpleNamespace

    from custom_agents.context_engine.base import ContextAssemblyRequest
    from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
    from custom_messages.contracts.routing_v1 import MessageHeader
    from custom_messages.contracts.task_v1 import TaskHistoryEntry

    ws_dir = tmp_path / "ws"
    git_dir = ws_dir / "users" / ALICE / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/feat/tight-budget\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "feat").mkdir(parents=True, exist_ok=True)
    (git_dir / "refs" / "heads" / "feat" / "tight-budget").write_text(
        "abcdef1234567890abcdef1234567890abcdef12\n", encoding="utf-8"
    )

    conv_store = ConversationStore(
        db_path=tmp_path / "brief_budget.db",
        artifacts_dir=tmp_path / "brief_budget_artifacts",
        storage_settings=_storage_settings(tmp_path, "brief_budget.db"),
    )
    conv_store.ensure_thread(
        conversation_id="conv_tight",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="coder_1",
        owner_agent_name="coder_1",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="t_tight",
    )

    task = Task(
        task_id="t_tight",
        problem_statement="A" * 1200,
        task_type=MessageMetaType.REQUEST,
    )
    fake_tm = SimpleNamespace(
        get_task=lambda tid: task if tid == "t_tight" else None,
        get_task_info=lambda _tid: None,
        render_earlier_turn_work_markdown=lambda _tid: "",
        render_execution_digest_markdown=lambda **_kw: "",
        summarize_task_history_markdown=lambda **_kw: "",
        render_task_query_history_markdown=lambda *_a, **_kw: "",
    )
    adapters = ContextEngineAdapters(
        build_request_time_context=lambda _m: "",
        build_request_conversation_context=lambda _m, _t: "",
        build_team_routing_prompt_context=lambda: "",
        verified_person_of=lambda _m: ALICE,
    )
    fake_model = SimpleNamespace(
        count_tokens=lambda messages=None, **_kw: max(1, len(str(messages or "")) // 4)
    )
    engine = DefaultContextEngine(
        agent_id="coder_1",
        logger=logging.getLogger("test_tight_ce"),
        task_manager=fake_tm,
        conversation_store=conv_store,
        conversation_compactor=None,
        system_prompt="CodeWritingAgent prompt " + ("x" * 1600),
        model=fake_model,
        workspace_dir=str(ws_dir),
        is_team_lead=False,
        named_agent_type="CodeWritingAgent",
        team_id=TEAM,
        workload_profile="coding",
        context_window_tokens=1600,
        reserved_output_tokens=200,
        soft_context_ratio=0.70,
        hard_limit_behavior="warn",
        adapters=adapters,
    )
    # Provide an ordinary working brief (~50 tokens) so we can verify both:
    # (1) soft-limit warning is never omitted when past soft_limit;
    # (2) ordinary brief survives even if combined ordinary+coding exceeds hard_limit - warning_headroom.
    ordinary_brief = "[Active Working Brief]\nGoal: keep ordinary brief alive."
    engine.working_brief_manager = SimpleNamespace(
        build_and_persist=lambda **_kw: SimpleNamespace(
            emitted=True,
            markdown=ordinary_brief,
            estimated_tokens=20,
            cache_hit=False,
            fingerprint="fp_tight",
        )
    )
    meta = MessageMeta(
        conversation_id="conv_tight",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ALICE),
    )
    req = ContextAssemblyRequest(
        incoming_content=task,
        incoming_header=MessageHeader(
            message_id="m_tight",
            from_agent_id="gateway",
            response_routing_key="gateway",
            timestamp="2026-01-01T00:00:00+00:00",
        ),
        incoming_meta=meta,
        identity_meta=meta,
        incoming_message_json="{}",
        execution_task_id="t_tight",
    )

    # Populate task history BEFORE measuring baseline so earlier_turn_work is included in baseline.
    task.execution_history = [
        TaskHistoryEntry(
            summary="edits",
            details={
                "event": "turn_work_before_wait",
                "tool_calls": [
                    {"tool": "file_write", "paths": [f"src/module_{i}.py"], "input": "{}", "status": "success"}
                    for i in range(6)
                ],
            },
        )
    ]

    # Measure exact baseline tokens with no brief and no soft-limit warning first.
    engine.workload_profile = "chat"
    engine.context_window_tokens = 100_000
    engine.working_brief_manager = SimpleNamespace(
        build_and_persist=lambda **_kw: SimpleNamespace(
            emitted=False, markdown="", estimated_tokens=0, cache_hit=False, fingerprint=""
        )
    )
    probe = engine.assemble(req)
    baseline = probe.estimated_tokens

    # Case 1: Past soft_limit with room for 180-token soft-limit warning + ordinary brief (~20 tokens),
    # not enough for ordinary + coding brief -> soft-limit warning is NEVER omitted and ordinary brief survives.
    engine.workload_profile = "coding"
    engine.working_brief_manager = SimpleNamespace(
        build_and_persist=lambda **_kw: SimpleNamespace(
            emitted=True,
            markdown=ordinary_brief,
            estimated_tokens=20,
            cache_hit=False,
            fingerprint="fp_tight",
        )
    )
    tight_hard_limit = baseline + 225
    engine.context_window_tokens = tight_hard_limit + engine.reserved_output_tokens
    engine.soft_context_ratio = (baseline - 20) / tight_hard_limit
    asm = engine.assemble(req)
    warning_names = [w.get("warning") for w in asm.warnings]
    assert "context_soft_limit_reached" in warning_names
    assert "context_soft_limit_warning_omitted" not in warning_names
    assert "context_preflight_warning" in [s.name for s in asm.sections]
    assert ordinary_brief in asm.dynamic_prompt
    assert "CODING WORKSPACE STATE" not in asm.dynamic_prompt

    # Case 2: Combined ordinary + coding brief is actually generated (remaining_for_coding >= 60),
    # then overflows the effective ceiling -> ordinary working brief still survives via fallback.
    overflow_hard_limit = baseline + 275
    engine.context_window_tokens = overflow_hard_limit + engine.reserved_output_tokens
    engine.soft_context_ratio = (baseline - 20) / overflow_hard_limit
    # Force an oversized ordinary brief that still fits alone (~75 tokens) while ordinary + coding (~140) exceeds 95.
    bigger_ordinary = "[Active Working Brief]\n" + ("Goal: keep this ordinary working brief intact. " * 6)
    engine.working_brief_manager = SimpleNamespace(
        build_and_persist=lambda **_kw: SimpleNamespace(
            emitted=True,
            markdown=bigger_ordinary,
            estimated_tokens=75,
            cache_hit=False,
            fingerprint="fp_bigger",
        )
    )
    asm_fallback = engine.assemble(req)
    assert "context_soft_limit_reached" in [w.get("warning") for w in asm_fallback.warnings]
    assert "context_soft_limit_warning_omitted" not in [w.get("warning") for w in asm_fallback.warnings]
    assert bigger_ordinary in asm_fallback.dynamic_prompt

    # Case 3: Pre-brief baseline sits inside (hard_limit - 180, hard_limit - 150) while already past
    # soft_limit: warning headroom must NOT drop to zero above hard_limit - 180, so optional Layer-4
    # briefs are skipped and the ~140-token model-visible soft-budget warning still fits cleanly.
    cliff_hard_limit = baseline + 165
    engine.context_window_tokens = cliff_hard_limit + engine.reserved_output_tokens
    engine.soft_context_ratio = (baseline - 20) / cliff_hard_limit
    engine.working_brief_manager = SimpleNamespace(
        build_and_persist=lambda **_kw: SimpleNamespace(
            emitted=True,
            markdown=bigger_ordinary,
            estimated_tokens=75,
            cache_hit=False,
            fingerprint="fp_cliff",
        )
    )
    asm_cliff = engine.assemble(req)
    cliff_warnings = [w.get("warning") for w in asm_cliff.warnings]
    assert "context_soft_limit_reached" in cliff_warnings
    assert "context_soft_limit_warning_omitted" not in cliff_warnings
    assert "context_preflight_warning" in [s.name for s in asm_cliff.sections]
    assert "active_working_brief" not in [s.name for s in asm_cliff.sections]
    assert bigger_ordinary not in asm_cliff.dynamic_prompt
    assert "CODING WORKSPACE STATE" not in asm_cliff.dynamic_prompt


def test_coding_clarity_batched_hysteresis_clearing_frontier_small_unseen_and_cache_stability(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import copy
    import logging
    from types import SimpleNamespace

    from strands.hooks import AfterModelCallEvent, BeforeModelCallEvent

    from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
    from custom_agents.filtered_tool_result_context import FilteredToolResultConversationManager
    from custom_agents.task_operation_runtime import TaskOperationRuntime
    from custom_agents.tool_result_offloader import TaskAwareWorkspaceStorage
    from ua_kernel.instance_layout import InstanceLayout

    class _WindowModel:
        def __init__(self, context_window_limit: int) -> None:
            self.context_window_limit = context_window_limit

        async def count_tokens(
            self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None
        ):
            return max(1, len(str(messages)) // 4)

        def estimate_utilization(self, input_tokens: int) -> float:
            return input_tokens / self.context_window_limit

    def _make_pair(tid: str, chars: int, tag: str) -> list[dict]:
        return [
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": tid, "name": "file_read"}}]},
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": tid,
                            "status": "success",
                            "content": [{"text": f"{tag}:" + ("x" * chars)}],
                        }
                    }
                ],
            },
        ]

    def _complete_call(manager, agent) -> None:
        state = {"request_state": {}}
        manager._on_before_model_call(BeforeModelCallEvent(agent=agent, invocation_state=state))
        manager._on_after_model_call(
            AfterModelCallEvent(
                agent=agent,
                invocation_state=state,
                stop_response=AfterModelCallEvent.ModelStopResponse(
                    message={"role": "assistant", "content": [{"text": "ok"}]},
                    stop_reason="end_turn",
                ),
            )
        )

    storage = TaskAwareWorkspaceStorage(
        artifact_root=InstanceLayout.at(tmp_path).tool_results_dir,
        agent_id="coder_1",
        team_id=TEAM,
    )

    # 1. Frontier coding model (200K window): trigger 56K -> target 32K.
    from default_values import AGENT_DEFAULTS

    assert "coding_clarity_clearing" in AGENT_DEFAULTS.inner_loop_context.value
    assert AGENT_DEFAULTS.inner_loop_context.value["coding_clarity_clearing"]["frontier_trigger_tokens"] == 56000

    frontier_model = _WindowModel(200_000)
    mgr = FilteredToolResultConversationManager(
        config={"preserve_recent_messages": 4},
        storage=storage,
        model=frontier_model,
        workload_profile="coding",
    )
    assert "workload_profile" not in mgr.config
    # Seed 5 old seen tool results (~8K tokens each = ~40K tokens, below 56K trigger).
    messages: list[dict] = []
    for i in range(5):
        messages.extend(_make_pair(f"seen_{i}", 32_000, f"payload_{i}"))
    agent = SimpleNamespace(
        messages=messages,
        model=frontier_model,
        workspace_dir=str(tmp_path),
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime(), current_task_id="t_clarity_1"),
    )

    before_below_trigger = copy.deepcopy(messages)
    _complete_call(mgr, agent)
    # Below 56K ceiling: ZERO mutations -> byte-identical prompt-cache prefix!
    assert messages == before_below_trigger

    # Append 2 more seen results (now ~54K -> still below 56K).
    messages.extend(_make_pair("seen_5", 24_000, "payload_5"))
    before_54k = copy.deepcopy(messages)
    _complete_call(mgr, agent)
    assert messages == before_54k

    # Append a NEW UNSEEN tool result (~12K tokens) pushing transcript to ~66K >= 56K trigger.
    messages.extend(_make_pair("unseen_fresh", 48_000, "FRESH_UNSEEN_RESULT"))
    unseen_text_before = messages[-1]["content"][0]["toolResult"]["content"][0]["text"]
    # Also add 2 tiny recent messages so seen_0..seen_4 are strictly older than preserve_recent=4.
    messages.append({"role": "assistant", "content": [{"text": "thinking"}]})
    messages.append({"role": "user", "content": [{"text": "continue"}]})

    caplog.clear()
    with caplog.at_level(logging.INFO):
        _complete_call(mgr, agent)

    # Coarse batch cleared stale already-seen results down to <= 32K, left unseen result verbatim!
    assert "event=coding_clarity_batch_cleared" in caplog.text
    assert mgr._message_token_count(messages) <= 32_000
    unseen_text_after = next(
        item["text"]
        for m in messages
        for c in m.get("content", [])
        if isinstance(c, dict) and "toolResult" in c and c["toolResult"].get("toolUseId") == "unseen_fresh"
        for item in c["toolResult"]["content"]
    )
    assert unseen_text_after == unseen_text_before
    # Reduced older tool results hold artifact handles pointing to saved files.
    reduced_texts = [
        item["text"]
        for m in messages
        for c in m.get("content", [])
        if isinstance(c, dict) and "toolResult" in c and str(c["toolResult"].get("toolUseId", "")).startswith("seen_")
        for item in c["toolResult"]["content"]
        if "artifact_manifest_path" in item["text"]
    ]
    assert len(reduced_texts) >= 3

    # Prompt-cache stability between batches: subsequent turns climbing back toward 56K make ZERO mutations.
    prefix_snapshot = copy.deepcopy(messages)
    messages.extend(_make_pair("seen_mid_1", 16_000, "mid_1"))
    _complete_call(mgr, agent)
    assert messages[: len(prefix_snapshot)] == prefix_snapshot

    messages.extend(_make_pair("seen_mid_2", 16_000, "mid_2"))
    _complete_call(mgr, agent)
    assert messages[: len(prefix_snapshot)] == prefix_snapshot

    # 2. High-floor clearing that stays above 56K: next_trigger prevents re-clearing on the next call,
    #    then reaching next_trigger fires a second coarse clearing batch.
    hf_mgr = FilteredToolResultConversationManager(
        config={"preserve_recent_messages": 4},
        storage=storage,
        model=frontier_model,
        workload_profile="coding",
    )
    hf_msgs: list[dict] = []
    # Two older seen results (~8K tokens total) + one huge recent/preserved block (~56K tokens) = ~64K.
    hf_msgs.extend(_make_pair("hf_old_1", 16_000, "hf_old_1"))
    hf_msgs.extend(_make_pair("hf_old_2", 16_000, "hf_old_2"))
    hf_msgs.append({"role": "assistant", "content": [{"text": "recent_anchor"}]})
    hf_msgs.append({"role": "user", "content": [{"text": "H" * 224_000}]})
    hf_agent = SimpleNamespace(
        messages=hf_msgs,
        model=frontier_model,
        workspace_dir=str(tmp_path),
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime(), current_task_id="t_clarity_hf"),
    )
    # Call 1 marks hf_old_1 and hf_old_2 seen (nothing cleared yet because they are unseen on call 1).
    _complete_call(hf_mgr, hf_agent)
    # Call 2 triggers first batch: clears hf_old_1 & hf_old_2, but total stays > 56K (~57K) due to recent block.
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _complete_call(hf_mgr, hf_agent)
    assert caplog.text.count("event=coding_clarity_batch_cleared") == 1
    assert hf_mgr._message_token_count(hf_msgs) > 56_000
    assert hf_mgr._coding_clarity_next_trigger_tokens is not None
    assert hf_mgr._coding_clarity_next_trigger_tokens > 56_000

    # Add a new seen block (~4K) — still below next_trigger (~69K) so call 3 makes ZERO mutations!
    hf_msgs.extend(_make_pair("hf_mid_1", 16_000, "hf_mid_1"))
    hf_msgs.extend([{"role": "assistant", "content": [{"text": "s1"}]}, {"role": "user", "content": [{"text": "s2"}]}])
    _complete_call(hf_mgr, hf_agent)  # marks hf_mid_1 seen
    snap_between_batches = copy.deepcopy(hf_msgs)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _complete_call(hf_mgr, hf_agent)
    assert hf_msgs == snap_between_batches
    assert "event=coding_clarity_batch_cleared" not in caplog.text

    # Push transcript past next_trigger (~75K) -> second coarse clearing batch fires!
    hf_msgs.extend(_make_pair("hf_mid_2", 24_000, "hf_mid_2"))
    hf_msgs.extend(_make_pair("hf_mid_3", 24_000, "hf_mid_3"))
    hf_msgs.extend([{"role": "assistant", "content": [{"text": "r1"}]}, {"role": "user", "content": [{"text": "r2"}]}])
    _complete_call(hf_mgr, hf_agent)  # marks hf_mid_2/3 seen & crosses next_trigger
    # Confirm a second batch clears hf_mid_1/2/3 once seen and past next_trigger.
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _complete_call(hf_mgr, hf_agent)
    assert caplog.text.count("event=coding_clarity_batch_cleared") >= 1 or any(
        "artifact_manifest_path" in item["text"]
        for m in hf_msgs
        for c in m.get("content", [])
        if isinstance(c, dict) and "toolResult" in c and c["toolResult"].get("toolUseId") == "hf_mid_1"
        for item in c["toolResult"]["content"]
    )

    # 3. Small-window coding model (48K window): triggers at 30K, clears to <= 18K.
    small_model = _WindowModel(48_000)
    small_mgr = FilteredToolResultConversationManager(
        config={"preserve_recent_messages": 2},
        storage=storage,
        model=small_model,
        workload_profile="coding",
    )
    small_msgs: list[dict] = []
    for i in range(4):
        small_msgs.extend(_make_pair(f"sm_{i}", 24_000, f"small_{i}"))
    small_agent = SimpleNamespace(
        messages=small_msgs,
        model=small_model,
        workspace_dir=str(tmp_path),
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime(), current_task_id="t_clarity_small"),
    )
    # Mark sm_0..sm_3 seen (~24K tokens, below 30K trigger -> untouched).
    snap_small = copy.deepcopy(small_msgs)
    _complete_call(small_mgr, small_agent)
    assert small_msgs == snap_small

    # Add unseen result pushing total to ~34K >= 30K trigger.
    small_msgs.extend(_make_pair("sm_unseen", 36_000, "SMALL_UNSEEN"))
    _complete_call(small_mgr, small_agent)
    assert small_mgr._message_token_count(small_msgs) <= 18_000
    assert small_msgs[-1]["content"][0]["toolResult"]["content"][0]["text"].startswith("SMALL_UNSEEN:")

    # 4. Chat workload profile does NOT trigger coding clarity clearing at 66K on a 200K model.
    chat_mgr = FilteredToolResultConversationManager(
        config={"preserve_recent_messages": 2},
        storage=storage,
        model=frontier_model,
        workload_profile="chat",
    )
    chat_msgs: list[dict] = []
    for i in range(6):
        chat_msgs.extend(_make_pair(f"chat_{i}", 44_000, f"chat_payload_{i}"))
    chat_agent = SimpleNamespace(
        messages=chat_msgs,
        model=frontier_model,
        workspace_dir=str(tmp_path),
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime(), current_task_id="t_chat"),
    )
    _complete_call(chat_mgr, chat_agent)
    chat_snap = copy.deepcopy(chat_msgs)
    _complete_call(chat_mgr, chat_agent)
    assert chat_msgs == chat_snap

    # 5. DefaultContextEngine passes workload_profile explicitly into build_inner_loop_conversation_manager.
    adapters = ContextEngineAdapters(
        build_request_time_context=lambda _m: "",
        build_request_conversation_context=lambda _m, _t: "",
        build_team_routing_prompt_context=lambda: "",
        verified_person_of=lambda _m: ALICE,
    )
    ce = DefaultContextEngine(
        agent_id="coder_1",
        logger=logging.getLogger("test_ce_mgr"),
        task_manager=SimpleNamespace(),
        conversation_store=None,
        conversation_compactor=None,
        system_prompt="coder",
        model=frontier_model,
        workspace_dir=str(tmp_path),
        workload_profile="coding",
        adapters=adapters,
    )
    built_mgr = ce.build_inner_loop_conversation_manager(storage)
    assert isinstance(built_mgr, FilteredToolResultConversationManager)
    assert built_mgr.workload_profile == "coding"
    assert "workload_profile" not in built_mgr.config
