"""Tests for additive conversation_turn_tags columns, structural/secret rules, carrier flags, search hygiene, and cascades."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import pytest

from storage.config import resolve_storage_settings
from storage.conversation_repository import (
    ConversationRepository,
    create_conversation_repository,
    delete_conversation_turn_batch_in_tx,
)
from storage.person_departure_repository import PersonDepartureRepository
from storage.sql_dialect import SQLITE
from topic_tags import (
    TOPIC_TAG_MAX,
    TURN_SIGNAL_CARRIER_STATUS,
    TURN_SIGNAL_CARRIER_TAG,
    TopicTagInputError,
    contains_secret_pattern,
    normalize_search_filter_tag,
    normalize_structural_tag,
    normalize_topic_tag,
)

TEAM = "team_tags_schema"
ALICE = "usr_alice"
BOB = "usr_bob"


def _repo(tmp_path: Path, name: str = "tags.db") -> tuple[ConversationRepository, Path]:
    db_path = tmp_path / name
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = create_conversation_repository(
        storage_settings=settings,
        artifacts_dir=tmp_path / "artifacts",
    )
    return repo, db_path


def _seed_turn(
    repo: ConversationRepository,
    *,
    conversation_id: str,
    task_id: str,
    owner: str = ALICE,
    subject: str = "Weekly update",
) -> int:
    repo.ensure_thread(
        conversation_id=conversation_id,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name=owner,
        requester_id=owner,
        root_task_id=task_id,
        subject_preview=subject,
        owner_canonical_user_id=owner,
    )
    turn = repo.append_turn(
        conversation_id=conversation_id,
        task_id=task_id,
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name=owner,
        requester_id=owner,
        correlation_id=f"corr_{task_id}",
        problem_text=subject,
        task_status="completed",
        owner_canonical_user_id=owner,
    )
    return int(turn["turn_index"])


def test_structural_tag_normalization_overlong_drop_and_secret_rejection() -> None:
    assert normalize_structural_tag("repo:Acme/Universal-Agents") == "repo:acme/universal-agents"
    assert normalize_structural_tag("pr:#413") == "pr:413"
    assert normalize_structural_tag("issue:99") == "issue:99"
    assert normalize_structural_tag("obj:obj_q2_launch") == "obj:obj_q2_launch"
    assert normalize_structural_tag("sched:sched_daily") == "sched:sched_daily"
    assert normalize_structural_tag("kb:runbooks/deploy/nats") == "kb:runbooks/deploy/nats"
    assert normalize_structural_tag("worker:CodingAgent") == "worker:codingagent"
    assert normalize_structural_tag("tool:github") == "tool:github"

    # Over-long structural tags MUST raise (caller drops with log) rather than silently truncating.
    overlong_kb = "kb:" + ("a/" * 40) + "leaf"
    assert len(overlong_kb) > TOPIC_TAG_MAX
    with pytest.raises(TopicTagInputError, match="dropped rather than truncated"):
        normalize_structural_tag(overlong_kb)

    # Invalid prefix or non-numeric PR fails cleanly.
    with pytest.raises(TopicTagInputError):
        normalize_structural_tag("unknown:foo")
    with pytest.raises(TopicTagInputError):
        normalize_structural_tag("pr:abc")
    with pytest.raises(TopicTagInputError):
        normalize_structural_tag("kb:../etc/passwd")

    # Secret patterns are rejected for BOTH structural and semantic/manual tags.
    for secret in (
        "ghp_0123456789abcdef0123456789abcdef0123",
        "sk-ant-api03-secretvalue0123456789abcdef",
        "Bearer eyJhbGciOiJIUzI1NiJ9.payload1234567890.signature12345678",
        "password=supersecret",
        "[REDACTED]",
        "AKIAIOSFODNN7EXAMPLE",
    ):
        assert contains_secret_pattern(secret) is True
        with pytest.raises(TopicTagInputError):
            normalize_topic_tag(secret)
        with pytest.raises(TopicTagInputError):
            normalize_structural_tag(f"kb:{secret}")

    assert normalize_search_filter_tag("pr:413") == "pr:413"
    assert normalize_search_filter_tag("repo:Acme/App") == "repo:acme/app"
    assert normalize_search_filter_tag("Release Notes") == "release-notes"


def test_inplace_upgrade_from_previous_turn_tags_table_and_held_departure_row(tmp_path: Path) -> None:
    """Verify C11: start from the previous conversation_turn_tags table with an existing row and a held row."""

    db_path = tmp_path / "legacy_upgrade.db"
    now = "2026-10-01T12:00:00+00:00"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE conversation_turn_tags (
                conversation_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                tag TEXT NOT NULL,
                team_id TEXT,
                canonical_user_id TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'manual',
                status TEXT NOT NULL DEFAULT 'active',
                created_by_agent_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (conversation_id, turn_index, tag)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO conversation_turn_tags (
                conversation_id, turn_index, tag, team_id, canonical_user_id, source,
                status, created_by_agent_id, created_at, updated_at
            ) VALUES ('conv_old', 1, 'legacy-tag', ?, ?, 'manual', 'active', 'lead_1', ?, ?)
            """,
            (TEAM, ALICE, now, now),
        )
        conn.commit()
    finally:
        conn.close()

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    # Opening repositories upgrades conversation_turn_tags in place via ensure_column.
    repo = create_conversation_repository(storage_settings=settings, artifacts_dir=tmp_path / "artifacts")
    departure = PersonDepartureRepository(settings)

    existing = repo.list_turn_tags(conversation_id="conv_old", turn_index=1)
    assert len(existing) == 1
    assert existing[0]["tag"] == "legacy-tag"
    assert existing[0]["scope_kind"] == "personal"
    assert existing[0]["tag_kind"] == "semantic"
    assert existing[0]["from_tainted_turn"] is False
    assert existing[0]["signal_flags_json"] == "{}"
    assert existing[0]["signal_flags"] == {}

    # Seed a pre-upgrade held row (without the 4 new columns) in person_held_rows and restore it!
    legacy_held_row = {
        "conversation_id": "conv_held_legacy",
        "turn_index": 2,
        "tag": "restored-legacy",
        "team_id": TEAM,
        "canonical_user_id": BOB,
        "source": "manual",
        "status": "active",
        "created_by_agent_id": "lead_1",
        "created_at": now,
        "updated_at": now,
    }
    with departure._connect() as dconn:  # noqa: SLF001 - test pre-upgrade held snapshot restore
        dconn.execute(
            """
            INSERT INTO person_held_rows (held_row_id, team_id, person_id, position, source_table, row_json, held_at)
            VALUES ('held_legacy_1', ?, ?, 0, 'conversation_turn_tags', ?, ?)
            """,
            (TEAM, BOB, json.dumps(legacy_held_row), now),
        )
        dconn.commit()

    restored = departure.restore_person_records(TEAM, BOB)
    assert restored >= 1
    restored_tags = repo.list_turn_tags(conversation_id="conv_held_legacy", turn_index=2)
    assert len(restored_tags) == 1
    assert restored_tags[0]["tag"] == "restored-legacy"
    assert restored_tags[0]["scope_kind"] == "personal"
    assert restored_tags[0]["tag_kind"] == "semantic"
    assert restored_tags[0]["from_tainted_turn"] is False


def test_tag_precedence_monotonic_taint_and_chatter_carrier_survive_departure_and_cleanup(tmp_path: Path) -> None:
    """Verify C03, C05, C09, C10: carrier row for no-tags chatter, monotonic taint, precedence, and cascades."""

    repo, db_path = _repo(tmp_path)
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    departure = PersonDepartureRepository(settings)

    turn_1 = _seed_turn(repo, conversation_id="conv_a", task_id="task_a1", owner=ALICE, subject="Thanks!")
    turn_2 = _seed_turn(repo, conversation_id="conv_a", task_id="task_a2", owner=ALICE, subject="PR review")

    # C03: Ephemeral chatter turn with tags=[] still stores signal_flags on reserved carrier row.
    chatter_flags = {
        "is_ephemeral_chatter": True,
        "has_decision_or_change": False,
        "has_open_loop": False,
        "possible_retraction": False,
        "matched_active_topic_id": None,
    }
    res = repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_1,
        tags=[],
        team_id=TEAM,
        canonical_user_id=ALICE,
        expected_owner_canonical_user_id=ALICE,
        source="system1_semantic",
        scope_kind="personal",
        tag_kind="semantic",
        from_tainted_turn=False,
        signal_flags=chatter_flags,
    )
    assert res == {"persisted": True, "tags": [], "signals_persisted": True}
    # Ordinary tag readers filter status='active' so carrier row is invisible there.
    assert repo.list_turn_tags(conversation_id="conv_a", turn_index=turn_1) == []
    # Canonical signal reader returns exact chatter flags.
    signals = repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_1)
    assert signals is not None
    assert signals["signal_flags"]["is_ephemeral_chatter"] is True
    assert signals["from_tainted_turn"] is False

    # C10 precedence (manual > structural > semantic) and monotonic from_tainted_turn.
    repo.tag_turn(
        conversation_id="conv_a",
        turn_index=turn_2,
        tag="deploy",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="agent_tool",
        tag_kind="manual",
        from_tainted_turn=False,
    )
    # Semantic update with taint=True keeps tag_kind='manual' and source='agent_tool', while taint becomes True.
    updated = repo.tag_turn(
        conversation_id="conv_a",
        turn_index=turn_2,
        tag="deploy",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="system1_semantic",
        tag_kind="semantic",
        from_tainted_turn=True,
    )
    assert updated["tag_kind"] == "manual"
    assert updated["source"] == "agent_tool"
    assert updated["from_tainted_turn"] is True

    # Re-tagging with from_tainted_turn=False never downgrades monotonic taint.
    still_tainted = repo.tag_turn(
        conversation_id="conv_a",
        turn_index=turn_2,
        tag="deploy",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="agent_tool",
        tag_kind="manual",
        from_tainted_turn=False,
    )
    assert still_tainted["from_tainted_turn"] is True

    # C09: list_recent_person_turn_tags excludes tainted tags by default and reports from_tainted_turn.
    repo.tag_turn(
        conversation_id="conv_a",
        turn_index=turn_2,
        tag="clean-topic",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="system1_semantic",
        tag_kind="semantic",
        from_tainted_turn=False,
    )
    clean_recent = repo.list_recent_person_turn_tags(team_id=TEAM, canonical_user_id=ALICE)
    assert [row["tag"] for row in clean_recent] == ["clean-topic"]
    all_recent = repo.list_recent_person_turn_tags(
        team_id=TEAM, canonical_user_id=ALICE, include_tainted=True
    )
    by_tag = {row["tag"]: row["from_tainted_turn"] for row in all_recent}
    assert by_tag == {"clean-topic": False, "deploy": True}

    # PersonDepartureRepository hold -> restore keeps BOTH active tags AND carrier row intact.
    held_count = departure.hold_person_records(TEAM, ALICE, at=datetime.now(timezone.utc))
    assert held_count > 0
    assert repo.list_turn_tags(conversation_id="conv_a", turn_index=turn_2) == []
    assert repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_1) is None

    # C05: Late tag write while turn is held/missing is dropped atomically with 0 orphaned rows!
    late_res = repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_1,
        tags=["late-tag"],
        team_id=TEAM,
        canonical_user_id=ALICE,
        expected_owner_canonical_user_id=ALICE,
        signal_flags={"is_ephemeral_chatter": True},
    )
    assert late_res["persisted"] is False
    assert repo.list_turn_tags(conversation_id="conv_a", turn_index=turn_1) == []
    assert repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_1) is None

    restored_count = departure.restore_person_records(TEAM, ALICE)
    assert restored_count > 0
    restored_signals = repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_1)
    assert restored_signals is not None
    assert restored_signals["signal_flags"]["is_ephemeral_chatter"] is True
    assert {row["tag"] for row in repo.list_turn_tags(conversation_id="conv_a", turn_index=turn_2)} == {
        "clean-topic",
        "deploy",
    }

    # History clean-up deletes BOTH active tags AND the carrier row.
    with repo._connect() as conn:  # noqa: SLF001 - test tx helper directly
        delete_conversation_turn_batch_in_tx(
            conn,
            SQLITE,
            items=[("conv_a", "task_a1", turn_1)],
            has_turn_tags=True,
            has_threads=True,
            has_artifacts=True,
            has_thread_tags=True,
            has_epochs=True,
        )
        conn.commit()
    assert repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_1) is None
    # Verify raw table has zero carrier rows left for turn_1.
    with repo._connect() as conn:
        raw_cnt = conn.execute(
            "SELECT COUNT(*) FROM conversation_turn_tags WHERE conversation_id = ? AND turn_index = ? AND tag = ? AND status = ?",
            ("conv_a", turn_1, TURN_SIGNAL_CARRIER_TAG, TURN_SIGNAL_CARRIER_STATUS),
        ).fetchone()[0]
    assert raw_cnt == 0


def test_search_past_threads_excludes_noisy_structural_tags_and_supports_exact_structural_filters(
    tmp_path: Path,
) -> None:
    """Verify C10: tool:/worker: tags do not pollute free-text search, while tags=['pr:413'] finds the thread."""

    repo, _ = _repo(tmp_path)
    t1 = _seed_turn(repo, conversation_id="conv_noise", task_id="task_n1", owner=ALICE, subject="Budget review")
    t2 = _seed_turn(repo, conversation_id="conv_pr", task_id="task_p1", owner=ALICE, subject="Release checklist")

    repo.tag_turn(
        conversation_id="conv_noise",
        turn_index=t1,
        tag="tool:web",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        tag_kind="structural",
    )
    repo.tag_turn(
        conversation_id="conv_noise",
        turn_index=t1,
        tag="worker:coding",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        tag_kind="structural",
    )
    repo.tag_turn(
        conversation_id="conv_pr",
        turn_index=t2,
        tag="pr:413",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        tag_kind="structural",
    )
    repo.tag_turn(
        conversation_id="conv_pr",
        turn_index=t2,
        tag="repo:acme/agents",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        tag_kind="structural",
    )
    repo.tag_turn(
        conversation_id="conv_pr",
        turn_index=t2,
        tag="tool:github",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        tag_kind="structural",
    )

    # Free-text query 'web' or 'coding' MUST NOT match solely on tool:web or worker:coding!
    assert repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, query="web")["threads"] == []
    assert repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, query="coding")["threads"] == []

    # Partial substring '41' does NOT match exact structural tag pr:413.
    assert repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, query="41")["threads"] == []

    # Exact structural tag filter tags=['pr:413'] finds conv_pr and hides tool:github from matched_tags!
    pr_res = repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, tags=["pr:413"])
    assert [row["conversation_id"] for row in pr_res["threads"]] == ["conv_pr"]
    assert "pr:413" in pr_res["threads"][0]["matched_tags"]
    assert "tool:github" not in pr_res["threads"][0]["matched_tags"]

    # Exact query token '413' matches pr:413 cleanly.
    exact_q = repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, query="413")
    assert [row["conversation_id"] for row in exact_q["threads"]] == ["conv_pr"]

    # Explicit filter tags=['tool:web'] still works when caller explicitly asks for it.
    explicit_tool = repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, tags=["tool:web"])
    assert [row["conversation_id"] for row in explicit_tool["threads"]] == ["conv_noise"]
    assert "tool:web" in explicit_tool["threads"][0]["matched_tags"]
