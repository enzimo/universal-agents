"""Tests for additive conversation_turn_tags columns, structural/secret rules, carrier flags, concurrency, and cascades."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator
from uuid import uuid4

import pytest

from storage.config import StorageSettings, resolve_storage_settings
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
    expand_search_filter_tags,
    normalize_search_filter_tag,
    normalize_structural_tag,
    normalize_topic_tag,
    sanitize_turn_signal_flags,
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
    task_status: str = "completed",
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
        task_status=task_status,
        owner_canonical_user_id=owner,
    )
    return int(turn["turn_index"])


def test_structural_tag_normalization_overlong_drop_and_secret_rejection(tmp_path: Path) -> None:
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

    with pytest.raises(TopicTagInputError):
        normalize_structural_tag("unknown:foo")
    with pytest.raises(TopicTagInputError):
        normalize_structural_tag("pr:abc")
    with pytest.raises(TopicTagInputError):
        normalize_structural_tag("kb:../etc/passwd")

    # Ordinary topic phrases must not be falsely rejected as secrets.
    for ordinary in (
        "basic authentication",
        "Basic Infrastructure",
        "bearer instruments",
        "sk-learn-pipeline-tuning",
    ):
        assert contains_secret_pattern(ordinary) is False, ordinary
        assert normalize_topic_tag(ordinary, reject_secrets=True)

    # Real secret patterns are rejected on write for BOTH structural and semantic/manual tags.
    for secret in (
        "ghp_0123456789abcdef0123456789abcdef0123",
        "sk-ant-api03-secretvalue0123456789abcdef",
        "sk-proj-99999999999999999999",
        "Bearer eyJhbGciOiJIUzI1NiJ9.payload1234567890.signature12345678",
        "Authorization: Basic dXNlcjpwYXNzMTIzNA==",
        "password=supersecret",
        "[REDACTED]",
        "AKIAIOSFODNN7EXAMPLE",
    ):
        assert contains_secret_pattern(secret) is True, secret
        with pytest.raises(TopicTagInputError):
            normalize_topic_tag(secret, reject_secrets=True)
        with pytest.raises(TopicTagInputError):
            normalize_structural_tag(f"kb:{secret}")

    # Untagging an already-stored tag that the secret check would reject on write still works.
    repo, _ = _repo(tmp_path)
    _seed_turn(repo, conversation_id="conv_old_secret", task_id="task_os1", owner=ALICE)
    with repo._connect() as conn:  # noqa: SLF001 - seed legacy stored thread tag directly
        now = "2026-10-01T00:00:00+00:00"
        conn.execute(
            """
            INSERT INTO conversation_thread_tags
            (conversation_id, tag, team_id, canonical_user_id, source, status, created_by_agent_id, created_at, updated_at)
            VALUES ('conv_old_secret', 'sk-proj-legacytag012345', ?, ?, 'manual', 'active', 'lead_1', ?, ?)
            """,
            (TEAM, ALICE, now, now),
        )
        conn.commit()
    assert repo.untag_thread(conversation_id="conv_old_secret", tag="sk-proj-legacytag012345") is True

    # Search filter expansion handles both exact structural tags and legacy ordinary forms.
    assert expand_search_filter_tags(["pr:413"]) == ["pr:413", "pr-413"]
    assert expand_search_filter_tags(["issue: login"]) == ["issue-login"]
    assert normalize_search_filter_tag("pr:413") == "pr:413"
    assert normalize_search_filter_tag("issue: login") == "issue-login"

    # Signal flags sanitizer restricts to known keys and rejects secrets in matched_active_topic_id.
    sanitized = sanitize_turn_signal_flags(
        {
            "is_ephemeral_chatter": 1,
            "has_decision_or_change": False,
            "matched_active_topic_id": "sk-proj-secret1234567890",
            "arbitrary_model_field": "private text",
        }
    )
    assert sanitized == {
        "is_ephemeral_chatter": True,
        "has_decision_or_change": False,
        "matched_active_topic_id": None,
    }


def test_inplace_upgrade_from_previous_turn_tags_table_and_manual_protection(tmp_path: Path) -> None:
    """Verify pre-upgrade rows and restored held rows keep manual-first protection."""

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
            ) VALUES ('conv_old', 1, 'legacy-tag', ?, ?, 'agent_tool', 'active', 'lead_1', ?, ?)
            """,
            (TEAM, ALICE, now, now),
        )
        conn.commit()
    finally:
        conn.close()

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = create_conversation_repository(storage_settings=settings, artifacts_dir=tmp_path / "artifacts")
    departure = PersonDepartureRepository(settings)

    existing = repo.list_turn_tags(conversation_id="conv_old", turn_index=1)
    assert len(existing) == 1
    assert existing[0]["tag"] == "legacy-tag"
    assert existing[0]["scope_kind"] == "personal"
    assert existing[0]["tag_kind"] == "semantic"
    assert existing[0]["from_tainted_turn"] is False
    assert existing[0]["signal_flags_json"] == "{}"

    # A semantic write against an upgraded source='agent_tool' row keeps manual protection.
    protected = repo.tag_turn(
        conversation_id="conv_old",
        turn_index=1,
        tag="legacy-tag",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="system1_semantic",
        tag_kind="semantic",
        from_tainted_turn=False,
    )
    assert protected["source"] == "agent_tool"
    assert protected["tag_kind"] == "manual"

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
    # Restored manual row is also protected against semantic overwrite!
    after_sem = repo.tag_turn(
        conversation_id="conv_held_legacy",
        turn_index=2,
        tag="restored-legacy",
        team_id=TEAM,
        canonical_user_id=BOB,
        source="system1_semantic",
        tag_kind="semantic",
    )
    assert after_sem["source"] == "manual"
    assert after_sem["tag_kind"] == "manual"


def test_tag_precedence_monotonic_taint_carrier_only_flags_and_cascades(tmp_path: Path) -> None:
    """Verify carrier signal flags, alive-turn checks, monotonic taint, manual precedence, and structural exclusions."""

    repo, db_path = _repo(tmp_path)
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    departure = PersonDepartureRepository(settings)

    turn_1 = _seed_turn(repo, conversation_id="conv_a", task_id="task_a1", owner=ALICE, subject="Thanks!")
    turn_2 = _seed_turn(repo, conversation_id="conv_a", task_id="task_a2", owner=ALICE, subject="PR review")
    repo.update_turn_completion(
        task_id="task_a2",
        task_status="completed",
        final_answer_text="Reviewed PR cleanly.",
        turn_summary_text="PR review complete.",
        origin_class="person",
        external_content_tainted=False,
        taint_sources=[],
    )

    # Ephemeral chatter turn with tags=[] stores signal_flags on carrier row only.
    chatter_flags = {
        "is_ephemeral_chatter": True,
        "has_decision_or_change": False,
        "has_open_loop": False,
        "possible_retraction": False,
        "matched_active_topic_id": None,
        "unexpected_extra": "dropped",
    }
    res = repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_1,
        expected_owner_canonical_user_id=ALICE,
        tags=[],
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="system1_semantic",
        scope_kind="personal",
        tag_kind="semantic",
        from_tainted_turn=False,
        signal_flags=chatter_flags,
    )
    assert res == {"persisted": True, "tags": [], "signals_persisted": True}
    assert repo.list_turn_tags(conversation_id="conv_a", turn_index=turn_1) == []
    signals = repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_1)
    assert signals is not None
    assert signals["signal_flags"]["is_ephemeral_chatter"] is True
    assert "unexpected_extra" not in signals["signal_flags"]

    # Active tags written alongside signal_flags do not receive signal_flags copies.
    repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_2,
        expected_owner_canonical_user_id=ALICE,
        tags=["release-plan"],
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="system1_semantic",
        signal_flags={"has_decision_or_change": True},
    )
    turn_2_tags = {row["tag"]: row for row in repo.list_turn_tags(conversation_id="conv_a", turn_index=turn_2)}
    assert turn_2_tags["release-plan"]["signal_flags"] == {}
    t2_signals = repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_2)
    assert t2_signals is not None and t2_signals["signal_flags"]["has_decision_or_change"] is True

    # Structural tags are excluded from list_recent_person_turn_tags and dropped if reused as semantic.
    repo.tag_turn(
        conversation_id="conv_a",
        turn_index=turn_2,
        tag="pr:413",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        tag_kind="structural",
    )
    reused_res = repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_2,
        expected_owner_canonical_user_id=ALICE,
        tags=["pr:413"],
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="system1_semantic",
        tag_kind="semantic",
    )
    assert reused_res == {"persisted": False, "tags": [], "signals_persisted": False}
    assert "pr-413" not in {row["tag"] for row in repo.list_turn_tags(conversation_id="conv_a", turn_index=turn_2)}

    # Equal-rank structural writes preserve personal scope and canonical_user_id in BOTH write orders.
    repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_2,
        expected_owner_canonical_user_id=ALICE,
        tags=["repo:acme/personal-first"],
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        scope_kind="personal",
        tag_kind="structural",
    )
    repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_2,
        expected_owner_canonical_user_id=ALICE,
        tags=["repo:acme/personal-first"],
        team_id=TEAM,
        canonical_user_id="",
        source="runtime_structural",
        scope_kind="task",
        tag_kind="structural",
    )
    repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_2,
        expected_owner_canonical_user_id=ALICE,
        tags=["repo:acme/task-first"],
        team_id=TEAM,
        canonical_user_id="",
        source="runtime_structural",
        scope_kind="task",
        tag_kind="structural",
    )
    repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_a",
        turn_index=turn_2,
        expected_owner_canonical_user_id=ALICE,
        tags=["repo:acme/task-first"],
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        scope_kind="personal",
        tag_kind="structural",
    )
    t2_by_tag = {row["tag"]: row for row in repo.list_turn_tags(conversation_id="conv_a", turn_index=turn_2)}
    assert t2_by_tag["repo:acme/personal-first"]["scope_kind"] == "personal"
    assert t2_by_tag["repo:acme/personal-first"]["canonical_user_id"] == ALICE
    assert t2_by_tag["repo:acme/task-first"]["scope_kind"] == "personal"
    assert t2_by_tag["repo:acme/task-first"]["canonical_user_id"] == ALICE

    # list_recent_person_turn_tags excludes tainted tags and excludes all structural tags.
    repo.tag_turn(
        conversation_id="conv_a",
        turn_index=turn_2,
        tag="tainted-topic",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="system1_semantic",
        tag_kind="semantic",
        from_tainted_turn=True,
    )
    clean_recent = repo.list_recent_person_turn_tags(team_id=TEAM, canonical_user_id=ALICE)
    assert [row["tag"] for row in clean_recent] == ["release-plan"]
    all_recent = repo.list_recent_person_turn_tags(
        team_id=TEAM, canonical_user_id=ALICE, include_tainted=True
    )
    assert {row["tag"]: row["from_tainted_turn"] for row in all_recent} == {
        "release-plan": False,
        "tainted-topic": True,
    }

    # Departure hold/restore/cleanup cascades keep active tags and carrier row aligned.
    assert departure.hold_person_records(TEAM, ALICE, at=datetime.now(timezone.utc)) > 0
    assert repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_1) is None
    assert (
        repo.persist_turn_tags_if_turn_alive(
            conversation_id="conv_a",
            turn_index=turn_1,
            expected_owner_canonical_user_id=ALICE,
            tags=["late-tag"],
            team_id=TEAM,
            canonical_user_id=ALICE,
            signal_flags={"is_ephemeral_chatter": True},
        )["persisted"]
        is False
    )
    assert departure.restore_person_records(TEAM, ALICE) > 0
    assert repo.get_turn_signal_flags(conversation_id="conv_a", turn_index=turn_1) is not None

    with repo._connect() as conn:  # noqa: SLF001 - verify cleanup removes carrier row too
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
    with repo._connect() as conn:
        raw_cnt = conn.execute(
            "SELECT COUNT(*) FROM conversation_turn_tags WHERE conversation_id = ? AND turn_index = ? AND tag = ? AND status = ?",
            ("conv_a", turn_1, TURN_SIGNAL_CARRIER_TAG, TURN_SIGNAL_CARRIER_STATUS),
        ).fetchone()[0]
    assert raw_cnt == 0


def test_sqlite_write_lock_blocks_interleaved_departure_cleanup_and_concurrent_tag_writers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SQLite BEGIN IMMEDIATE blocks departure/cleanup between check and write and serializes concurrent writers."""

    repo, db_path = _repo(tmp_path, "sqlite_lock.db")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    departure = PersonDepartureRepository(settings)
    t1 = _seed_turn(repo, conversation_id="conv_race", task_id="task_r1", owner=ALICE)

    # Attempt departure from a second connection right after the turn check and before first upsert.
    orig_upsert = repo._upsert_turn_tag_on_conn  # noqa: SLF001
    departure_errors: list[BaseException] = []
    injected = {"done": False}

    def _racing_upsert(*args: Any, **kwargs: Any) -> Any:
        if not injected["done"]:
            injected["done"] = True
            # Second connection tries to begin a write for departure with a short busy timeout.
            conn2 = sqlite3.connect(db_path, timeout=0.05)
            try:
                conn2.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                departure_errors.append(exc)
            finally:
                conn2.close()
        return orig_upsert(*args, **kwargs)

    monkeypatch.setattr(repo, "_upsert_turn_tag_on_conn", _racing_upsert)
    result = repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_race",
        turn_index=t1,
        expected_owner_canonical_user_id=ALICE,
        tags=["late-topic"],
        team_id=TEAM,
        canonical_user_id=ALICE,
        signal_flags={"is_ephemeral_chatter": False},
    )
    assert result["persisted"] is True
    # The competing writer was blocked by BEGIN IMMEDIATE ('database is locked')!
    assert len(departure_errors) == 1
    assert "locked" in str(departure_errors[0]).lower()
    monkeypatch.undo()

    # Now hold departure cleanly and prove zero rows stay behind.
    assert departure.hold_person_records(TEAM, ALICE, at=datetime.now(timezone.utc)) > 0
    with repo._connect() as conn:
        leftover = conn.execute(
            "SELECT COUNT(*) FROM conversation_turn_tags WHERE conversation_id = 'conv_race'"
        ).fetchone()[0]
    assert leftover == 0

    # Concurrent tag_turn (manual+tainted) vs persist_turn_tags_if_turn_alive (semantic+clean).
    t2 = _seed_turn(repo, conversation_id="conv_conc", task_id="task_c1", owner=ALICE)
    repo.tag_turn(
        conversation_id="conv_conc",
        turn_index=t2,
        tag="shared-tag",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="agent_tool",
        tag_kind="manual",
        from_tainted_turn=False,
    )
    errors: list[BaseException] = []

    def _run_manual_tainted() -> None:
        try:
            repo.tag_turn(
                conversation_id="conv_conc",
                turn_index=t2,
                tag="shared-tag",
                team_id=TEAM,
                canonical_user_id=ALICE,
                source="agent_tool",
                tag_kind="manual",
                from_tainted_turn=True,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _run_semantic_clean() -> None:
        try:
            repo.persist_turn_tags_if_turn_alive(
                conversation_id="conv_conc",
                turn_index=t2,
                expected_owner_canonical_user_id=ALICE,
                tags=["shared-tag"],
                team_id=TEAM,
                canonical_user_id=ALICE,
                source="system1_semantic",
                tag_kind="semantic",
                from_tainted_turn=False,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    th1 = threading.Thread(target=_run_manual_tainted)
    th2 = threading.Thread(target=_run_semantic_clean)
    th1.start()
    th2.start()
    th1.join()
    th2.join()
    assert errors == []
    final_row = repo.list_turn_tags(conversation_id="conv_conc", turn_index=t2)[0]
    assert final_row["tag_kind"] == "manual"
    assert final_row["source"] == "agent_tool"
    assert final_row["from_tainted_turn"] is True


def test_search_past_threads_structural_filters_and_legacy_tag_compat(tmp_path: Path) -> None:
    """Verify legacy 'pr:413'/'issue: login' filters still work alongside structural tags without noise."""

    repo, _ = _repo(tmp_path)
    t1 = _seed_turn(repo, conversation_id="conv_noise", task_id="task_n1", owner=ALICE, subject="Budget review")
    t2 = _seed_turn(repo, conversation_id="conv_pr", task_id="task_p1", owner=ALICE, subject="Release checklist")
    _seed_turn(repo, conversation_id="conv_legacy_pr", task_id="task_lp1", owner=ALICE, subject="Old PR notes")
    _seed_turn(repo, conversation_id="conv_issue_text", task_id="task_it1", owner=ALICE, subject="Login help")

    # Legacy manual thread tags stored as normalized 'pr-413' and 'issue-login'.
    repo.tag_thread(conversation_id="conv_legacy_pr", tag="pr:413", team_id=TEAM, canonical_user_id=ALICE)
    repo.tag_thread(conversation_id="conv_issue_text", tag="issue: login", team_id=TEAM, canonical_user_id=ALICE)

    # Structural tags on conv_noise and conv_pr.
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
        tag="tool:github",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="runtime_structural",
        tag_kind="structural",
    )

    # Free-text 'web' / 'coding' / partial '41' do not match noisy or structural tags.
    assert repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, query="web")["threads"] == []
    assert repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, query="coding")["threads"] == []
    partial_41_cids = [
        row["conversation_id"]
        for row in repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, query="41")["threads"]
    ]
    assert "conv_pr" not in partial_41_cids

    # tags=['pr:413'] finds both the legacy 'pr-413' thread and the structural 'pr:413' turn.
    pr_res = repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, tags=["pr:413"])
    found_cids = {row["conversation_id"] for row in pr_res["threads"]}
    assert found_cids == {"conv_pr", "conv_legacy_pr"}
    pr_card = next(row for row in pr_res["threads"] if row["conversation_id"] == "conv_pr")
    assert "pr:413" in pr_card["matched_tags"]
    assert "tool:github" not in pr_card["matched_tags"]

    # tags=['issue: login'] does not raise and finds the legacy 'issue-login' thread.
    issue_res = repo.search_past_threads(owner_canonical_user_id=ALICE, team_id=TEAM, tags=["issue: login"])
    assert [row["conversation_id"] for row in issue_res["threads"]] == ["conv_issue_text"]


@contextmanager
def _postgres_storage() -> Iterator[StorageSettings]:
    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL turn-tag tests")
    schema = "turn_tags_test_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    scoped_dsn = make_conninfo(dsn, options=f"-c search_path={schema}")
    try:
        yield resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": scoped_dsn}})
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            conn.commit()


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.integration
def test_postgres_interleaved_departure_and_concurrent_tag_writers(tmp_path: Path) -> None:
    """Verify interleaved departure blocking and concurrent tag writer serialization on live PostgreSQL."""

    with _postgres_storage() as pg_settings:
        repo = create_conversation_repository(storage_settings=pg_settings, artifacts_dir=tmp_path / "pg_art")
        departure = PersonDepartureRepository(pg_settings)
        t1 = _seed_turn(repo, conversation_id="pg_conv_race", task_id="pg_task_1", owner=ALICE)

        # Interleave departure while persist_turn_tags_if_turn_alive holds _write() + FOR UPDATE.
        entered_upsert = threading.Event()
        release_upsert = threading.Event()
        orig_upsert = repo._upsert_turn_tag_on_conn  # noqa: SLF001
        once = {"hit": False}

        def _slow_upsert(*args: Any, **kwargs: Any) -> Any:
            if not once["hit"]:
                once["hit"] = True
                entered_upsert.set()
                release_upsert.wait(timeout=3.0)
            return orig_upsert(*args, **kwargs)

        repo._upsert_turn_tag_on_conn = _slow_upsert  # type: ignore[method-assign] # noqa: SLF001
        write_result: dict[str, Any] = {}

        def _bg_write() -> None:
            write_result.update(
                repo.persist_turn_tags_if_turn_alive(
                    conversation_id="pg_conv_race",
                    turn_index=t1,
                    expected_owner_canonical_user_id=ALICE,
                    tags=["pg-late"],
                    team_id=TEAM,
                    canonical_user_id=ALICE,
                    signal_flags={"is_ephemeral_chatter": False},
                )
            )

        t_write = threading.Thread(target=_bg_write)
        t_write.start()
        assert entered_upsert.wait(timeout=3.0)

        departure_done = threading.Event()

        def _bg_departure() -> None:
            departure.hold_person_records(TEAM, ALICE, at=datetime.now(timezone.utc))
            departure_done.set()

        t_dep = threading.Thread(target=_bg_departure)
        t_dep.start()
        # Departure must wait behind the row/write lock until the tag transaction finishes.
        assert not departure_done.wait(timeout=0.15)
        release_upsert.set()
        t_write.join(timeout=5.0)
        t_dep.join(timeout=5.0)
        repo._upsert_turn_tag_on_conn = orig_upsert  # type: ignore[method-assign] # noqa: SLF001

        assert write_result.get("persisted") is True
        assert departure_done.is_set()
        # Departure swept everything cleanly: zero leftover rows in conversation_turn_tags!
        with repo._connect() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM conversation_turn_tags WHERE conversation_id = %s",
                ("pg_conv_race",),
            ).fetchone()[0]
        assert int(cnt) == 0

        # Concurrent manual+tainted tag_turn vs semantic+clean persist_turn_tags_if_turn_alive.
        t2 = _seed_turn(repo, conversation_id="pg_conv_conc", task_id="pg_task_2", owner=BOB)
        repo.tag_turn(
            conversation_id="pg_conv_conc",
            turn_index=t2,
            tag="pg-shared",
            team_id=TEAM,
            canonical_user_id=BOB,
            source="agent_tool",
            tag_kind="manual",
            from_tainted_turn=False,
        )
        errs: list[BaseException] = []

        def _pg_manual() -> None:
            try:
                repo.tag_turn(
                    conversation_id="pg_conv_conc",
                    turn_index=t2,
                    tag="pg-shared",
                    team_id=TEAM,
                    canonical_user_id=BOB,
                    source="agent_tool",
                    tag_kind="manual",
                    from_tainted_turn=True,
                )
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        def _pg_sem() -> None:
            try:
                repo.persist_turn_tags_if_turn_alive(
                    conversation_id="pg_conv_conc",
                    turn_index=t2,
                    expected_owner_canonical_user_id=BOB,
                    tags=["pg-shared"],
                    team_id=TEAM,
                    canonical_user_id=BOB,
                    source="system1_semantic",
                    tag_kind="semantic",
                    from_tainted_turn=False,
                )
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        p1 = threading.Thread(target=_pg_manual)
        p2 = threading.Thread(target=_pg_sem)
        p1.start()
        p2.start()
        p1.join()
        p2.join()
        assert errs == []
        row = repo.list_turn_tags(conversation_id="pg_conv_conc", turn_index=t2)[0]
        assert row["tag_kind"] == "manual"
        assert row["source"] == "agent_tool"
        assert row["from_tainted_turn"] is True


def test_taint_propagation_for_tag_turn_tool_upgraded_rows_expected_task_id_and_manual_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _tag_turn taint, pre-upgrade tainted/unknown-origin exclusion, expected_task_id reuse guard, and manual tag metadata preservation."""
    from types import SimpleNamespace
    from custom_tools.providers import memory as memory_provider
    from storage.conversation_repository import SqliteConversationRepository

    repo = SqliteConversationRepository(
        tmp_path / "conv_taint_reuse_meta.db",
        artifacts_dir=tmp_path / "artifacts",
    )

    # 1. Pre-upgrade tainted & unknown-origin turns whose conversation_turn_tags.from_tainted_turn defaulted to 0.
    t_clean = _seed_turn(repo, conversation_id="conv_upg", task_id="task_clean", owner=ALICE)
    repo.update_turn_completion(
        task_id="task_clean",
        task_status="completed",
        final_answer_text="clean answer",
        turn_summary_text="clean summary",
        origin_class="person",
        external_content_tainted=False,
        taint_sources=[],
    )
    t_tainted = _seed_turn(repo, conversation_id="conv_upg", task_id="task_tainted", owner=ALICE)
    repo.update_turn_completion(
        task_id="task_tainted",
        task_status="completed",
        final_answer_text="fetched web page",
        turn_summary_text="tainted summary",
        origin_class="external_tainted",
        external_content_tainted=True,
        taint_sources=["web_fetch"],
    )
    t_unknown = _seed_turn(repo, conversation_id="conv_upg", task_id="task_unknown", owner=ALICE)
    repo.update_turn_completion(
        task_id="task_unknown",
        task_status="completed",
        final_answer_text="unknown provenance",
        turn_summary_text="unknown summary",
        origin_class="unknown",
        external_content_tainted=False,
        taint_sources=[],
    )
    # Pre-upgrade completed turn whose origin_class defaulted to '' (empty string).
    t_blank_done = _seed_turn(repo, conversation_id="conv_upg", task_id="task_blank_done", owner=ALICE)
    repo.update_turn_completion(
        task_id="task_blank_done",
        task_status="completed",
        final_answer_text="pre-upgrade answer",
        turn_summary_text="pre-upgrade summary",
        origin_class="",
        external_content_tainted=False,
        taint_sources=[],
    )

    # Simulate upgraded pre-v0.11.1 rows where from_tainted_turn defaulted to 0 via raw SQL insert.
    with repo._write() as conn:
        for t_idx, tag_name in (
            (t_clean, "clean-legacy-tag"),
            (t_tainted, "tainted-legacy-tag"),
            (t_unknown, "unknown-legacy-tag"),
            (t_blank_done, "blank-origin-legacy-tag"),
        ):
            conn.execute(
                """
                INSERT INTO conversation_turn_tags (
                    conversation_id, turn_index, tag, team_id, canonical_user_id, source,
                    status, created_by_agent_id, scope_kind, tag_kind, from_tainted_turn,
                    signal_flags_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'manual', 'active', 'lead_old', 'personal', 'semantic', 0, '{}',
                          '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                """,
                ("conv_upg", t_idx, tag_name, TEAM, ALICE),
            )

    clean_only = repo.list_recent_person_turn_tags(
        team_id=TEAM, canonical_user_id=ALICE, include_tainted=False
    )
    assert [row["tag"] for row in clean_only] == ["clean-legacy-tag"]
    with_tainted = {
        row["tag"]: row["from_tainted_turn"]
        for row in repo.list_recent_person_turn_tags(
            team_id=TEAM, canonical_user_id=ALICE, include_tainted=True
        )
    }
    assert with_tainted == {
        "clean-legacy-tag": False,
        "tainted-legacy-tag": True,
        "unknown-legacy-tag": True,
        "blank-origin-legacy-tag": True,
    }

    # tag_turn on a completed blank-origin turn marks it tainted, whereas an in-progress
    # blank-origin turn (origin_class='' before completion) is NOT permanently tainted.
    t_blank_inflight = _seed_turn(
        repo,
        conversation_id="conv_upg",
        task_id="task_blank_inflight",
        owner=ALICE,
        task_status="in_progress",
    )
    done_tag = repo.tag_turn(
        conversation_id="conv_upg",
        turn_index=t_blank_done,
        tag="blank-done-manual",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="agent_tool",
        tag_kind="manual",
    )
    assert done_tag["from_tainted_turn"] is True
    inflight_tag = repo.tag_turn(
        conversation_id="conv_upg",
        turn_index=t_blank_inflight,
        tag="inflight-manual",
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="agent_tool",
        tag_kind="manual",
    )
    assert inflight_tag["from_tainted_turn"] is False

    # 2. _tag_turn tool propagates BOTH target-turn taint and active-task taint.
    repo.record_task_provenance_taint(
        root_task_id="active_tainted_root",
        team_id=TEAM,
        tainted=True,
        taint_sources=["web_fetch"],
    )
    fake_agent = SimpleNamespace(
        id="lead_manual",
        team_id=TEAM,
        stores=SimpleNamespace(conversation_store=repo),
    )
    monkeypatch.setattr(memory_provider, "_conversation_store_for_agent", lambda _a: repo)

    # Calling _tag_turn on a clean turn while executing inside a tainted active task -> from_tainted_turn=True.
    monkeypatch.setattr(
        "custom_agents.turn_provenance.resolve_provenance_root_task_ids",
        lambda _a, task_id=None: ["active_tainted_root"],
    )
    res_active = memory_provider._tag_turn(
        fake_agent, ALICE, conversation_id="conv_upg", turn_index=t_clean, tags=["active-tainted-tag"]
    )
    assert res_active["tags"][0]["from_tainted_turn"] is True

    # Calling _tag_turn from a clean active task targeting a tainted turn -> from_tainted_turn=True.
    monkeypatch.setattr(
        "custom_agents.turn_provenance.resolve_provenance_root_task_ids",
        lambda _a, task_id=None: [],
    )
    res_target = memory_provider._tag_turn(
        fake_agent, ALICE, conversation_id="conv_upg", turn_index=t_tainted, tags=["target-tainted-tag"]
    )
    assert res_target["tags"][0]["from_tainted_turn"] is True
    assert [
        row["tag"]
        for row in repo.list_recent_person_turn_tags(
            team_id=TEAM, canonical_user_id=ALICE, include_tainted=False
        )
    ] == ["clean-legacy-tag"]

    # 3. Higher-priority manual tag preserves created_by_agent_id and team_id when lower-priority write arrives.
    repo.tag_turn(
        conversation_id="conv_upg",
        turn_index=t_clean,
        tag="owner-meta-tag",
        team_id="team_original",
        canonical_user_id=ALICE,
        source="agent_tool",
        created_by_agent_id="lead_manual_orig",
        tag_kind="manual",
    )
    repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_upg",
        turn_index=t_clean,
        expected_owner_canonical_user_id=ALICE,
        expected_task_id="task_clean",
        tags=["owner-meta-tag"],
        team_id="team_other",
        canonical_user_id=ALICE,
        source="system1_semantic",
        created_by_agent_id="worker_bg",
        scope_kind="personal",
        tag_kind="semantic",
    )
    preserved = next(
        row
        for row in repo.list_turn_tags(conversation_id="conv_upg", turn_index=t_clean)
        if row["tag"] == "owner-meta-tag"
    )
    assert preserved["tag_kind"] == "manual"
    assert preserved["source"] == "agent_tool"
    assert preserved["created_by_agent_id"] == "lead_manual_orig"
    assert preserved["team_id"] == "team_original"

    # 4. expected_task_id prevents a late write from attaching to a brand-new turn reusing the same turn_index.
    t_old = _seed_turn(repo, conversation_id="conv_reuse", task_id="task_old_1", owner=ALICE)
    assert t_old == 1
    with repo._write() as conn:
        conn.execute(
            "DELETE FROM conversation_task_links WHERE conversation_id = ? AND task_id = ?",
            ("conv_reuse", "task_old_1"),
        )
    t_new = _seed_turn(repo, conversation_id="conv_reuse", task_id="task_new_1", owner=ALICE)
    assert t_new == 1
    dropped = repo.persist_turn_tags_if_turn_alive(
        conversation_id="conv_reuse",
        turn_index=1,
        expected_owner_canonical_user_id=ALICE,
        expected_task_id="task_old_1",
        tags=["stale-tag-from-deleted-turn"],
        team_id=TEAM,
        canonical_user_id=ALICE,
        source="system1_semantic",
        tag_kind="semantic",
    )
    assert dropped["persisted"] is False
    assert repo.list_turn_tags(conversation_id="conv_reuse", turn_index=1) == []
