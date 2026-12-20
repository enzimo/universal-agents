"""Tests for coding workload profile auto-selection, overrides, and MemReview exclusion."""

from __future__ import annotations

from pathlib import Path
import pytest

from config_loader import Config, load_config, resolve_agent_type_settings
from custom_agents.agent_catalog import load_agent_catalog
from custom_agents.coding_workload_profile import (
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

    # 1. Pre-compaction review skips CodeWritingAgent and non-lead coding profile turns.
    code_thread = _seed_thread("conv_code_pre", "task_code_pre", "coder_1")
    code_turns = conv_store.get_conversation_turns(conversation_id="conv_code_pre", limit=10)
    assert (
        enqueue_pre_compaction_review_job(
            memory_review_store=review_store,
            conversation_store=conv_store,
            team_id=TEAM,
            named_agent_type="CodeWritingAgent",
            agent_id="coder_1",
            is_team_lead=False,
            workload_profile="coding",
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
            workload_profile="coding",
            thread=code_thread,
            turns_to_compact=code_turns,
            memory_config=memory_config,
        )
        is None
    )

    # 2. Pre-compaction review STILL enqueues for person-facing TeamLead turns (even if profile is 'coding').
    lead_thread = _seed_thread("conv_lead_pre", "task_lead_pre", "lead_1")
    lead_turns = conv_store.get_conversation_turns(conversation_id="conv_lead_pre", limit=10)
    lead_pre_job = enqueue_pre_compaction_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        workload_profile="coding",
        thread=lead_thread,
        turns_to_compact=lead_turns,
        memory_config=memory_config,
    )
    assert lead_pre_job is not None

    # 3. Post-turn review skips direct coding worker turns, keeps TeamLead turns, and does not blank-skip non-coding workers.
    assert is_coding_worker_for_memory_review(named_agent_type="ResearchComparisonAgent", workload_profile="chat", is_team_lead=False) is False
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
            workload_profile="coding",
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
        workload_profile="chat",
        task=Task(task_id="task_lead_post", problem_statement="Please remember I prefer concise updates.", task_type=MessageMetaType.REQUEST),
        msg_meta=meta_lead,
        canonical_user_id=ALICE,
        task_status="completed",
        memory_config=memory_config,
        trigger="turn_cadence",
    )
    assert lead_post_job is not None
