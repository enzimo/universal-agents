"""Portable recovery behavior, independent of transport, databases and the SDK."""

import json
import logging
from pathlib import Path

import pytest

from custom_agents.runtime_snapshot_codec import SnapshotSource, restore_snapshot_state
from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
from tests.runtime_snapshot_fixtures import snapshot_json


CORPUS = json.loads((Path(__file__).resolve().parents[1] / "data/contracts/runtime-snapshots/v3/recovery.json").read_text())


@pytest.mark.parametrize("case", CORPUS["cases"], ids=lambda case: case["id"])
def test_language_neutral_recovery_corpus(case):
    if case.get("reject"):
        with pytest.raises(ValueError):
            restore(case["snapshots"], cancelled=case["cancelled"])
        return
    state = restore(case["snapshots"], cancelled=case["cancelled"])
    assert {
        "tasks": sorted(state.task_state.tasks),
        "queue": list(state.task_state.task_queue),
        "outbox": {key: record.status for key, record in state.execution_state.turn_action_outbox.items()},
        "mailbox": {key: event.status for key, event in state.execution_state.runtime_mailbox_events.items()},
    } == case["expected"]


def restore(documents, *, cancelled=()):
    sources = [SnapshotSource(f"owner_{i}", "2026-09-07T00:00:00+00:00", decode_runtime_snapshot(json.dumps(doc)))
               for i, doc in enumerate(documents)]
    return restore_snapshot_state(sources, cancelled=set(cancelled), plans_enabled=True,
                                  objectives_enabled=True, logger=logging.getLogger(__name__))


@pytest.mark.parametrize("corrupt", [
    lambda doc: doc.update(schema_version=2),
    lambda doc: doc.update(unknown_state={}),
    lambda doc: doc["tasks"][0].update(task_id="different_identity"),
    lambda doc: doc.update(turn_action_outbox={"broken": {"action_id": "broken"}}),
    lambda doc: doc.update(turn_action_batches={"wrong_key": {"batch_id": "batch", "source_task_id": "work"}}),
])
def test_invalid_snapshot_rejects_whole_document_instead_of_dropping_records(corrupt):
    snapshot = json.loads(snapshot_json())
    corrupt(snapshot)
    with pytest.raises(ValueError):
        decode_runtime_snapshot(json.dumps(snapshot))


def _make_single_task_test_manager(tmp_path: Path):
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
    from custom_messages.enums import MessageMetaType
    from storage.config import resolve_storage_settings

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "single_task.db")}}
    )
    manager = TaskManager(storage_settings=settings, db_path=settings.sqlite_path or "unused.db")
    manager.set_owner_identity("agent_single_1", "SingleWorker", "team_single", "Worker")
    for task_id, size in (("small", 20), ("large", 500_000)):
        task = Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            execution_history=[TaskHistoryEntry(summary="x" * size)],
        )
        manager.add_task(task, MessageHeader(), MessageMeta(), owner_person_id=None)
    return manager


def test_single_task_digest_guard_covers_all_map_sections():
    from custom_agents.task_manager_runtime_snapshots import (
        _SINGLE_TASK_IMMUTABLE_SECTIONS,
        _SINGLE_TASK_UPSERT_LINK_SECTIONS,
    )
    from storage.runtime_snapshot_layout import MAP_SECTIONS

    immutable = set(_SINGLE_TASK_IMMUTABLE_SECTIONS)
    links = set(_SINGLE_TASK_UPSERT_LINK_SECTIONS)
    term = {"terminalization_records"}
    assert immutable.isdisjoint(links)
    assert immutable.isdisjoint(term)
    assert links.isdisjoint(term)
    assert immutable | links | term == set(MAP_SECTIONS)


def test_audited_single_task_sites_use_save_task_runtime_task_without_writing_other_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from custom_agents.task_manager import (
        advance_protocol1_custody_sequence,
        confirm_protocol1_custody,
        mark_protocol1_awaiting_custody,
        mark_protocol1_stale_on_confirm,
    )
    from custom_messages.contracts.task_v1 import TaskQuery
    from custom_messages.enums import MessageMetaType, ProgressState
    from storage.work_ledger_sql import WorkLedgerChanges, WorkLedgerEventAppend

    manager = _make_single_task_test_manager(tmp_path)
    repo = manager.runtime_state_store._repository
    orig_write = repo._write_task_records
    orig_full = repo.save_task_runtime
    orig_single = repo.save_task_runtime_task
    writes: list[tuple[dict[tuple[str, str], str], bool]] = []
    full_calls = 0
    single_ledger_calls: list[object] = []

    def observe_write(conn, owner, records, *, replace_all, team_id):
        writes.append((dict(records), replace_all))
        return orig_write(conn, owner, records, replace_all=replace_all, team_id=team_id)

    def observe_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return orig_full(*args, **kwargs)

    def observe_single(*args, **kwargs):
        single_ledger_calls.append(kwargs.get("work_ledger_changes"))
        return orig_single(*args, **kwargs)

    monkeypatch.setattr(repo, "_write_task_records", observe_write)
    monkeypatch.setattr(repo, "save_task_runtime", observe_full)
    monkeypatch.setattr(repo, "save_task_runtime_task", observe_single)

    # 1. set_task_plan(log_history=False) -> single-task save
    manager.set_task_plan("small", task_plan="Focused single-task plan", log_history=False)
    assert full_calls == 0
    assert len(writes) == 1
    records, replace_all = writes[-1]
    assert replace_all is False
    assert {key for section, key in records if section == "tasks"} == {"small"}
    assert sum(len(payload) for payload in records.values()) < 20_000

    # 2. Protocol 1 custody mutation helpers -> single-task saves
    assert mark_protocol1_awaiting_custody(
        manager,
        "small",
        awaiting_since="2026-12-15T00:00:00+00:00",
        custody_token=1,
    )
    assert confirm_protocol1_custody(
        manager,
        "small",
        custody_token=2,
        sequence=3,
        custody_window={"seconds": 300},
    )
    assert advance_protocol1_custody_sequence(manager, "small", sequence=4)
    assert mark_protocol1_stale_on_confirm(manager, "small", enabled=True)
    assert full_calls == 0
    assert all(not ra for _, ra in writes)
    assert all(
        {key for section, key in rec if section == "tasks"} == {"small"}
        for rec, _ in writes
    )

    # 3. Single-task save forwards work_ledger_changes directly to save_task_runtime_task
    ledger_changes = WorkLedgerChanges(
        events=(
            WorkLedgerEventAppend(
                event_id="evt-single-1",
                kind="note",
                effect="info",
                summary="saved via single-task path",
                task_id="small",
                root_task_id="small",
                now="2026-12-15T00:01:00+00:00",
            ),
        )
    )
    manager.runtime_snapshot_coordinator._persist_runtime_state(
        task_id="small",
        work_ledger_changes=ledger_changes,
        single_task=True,
    )
    assert full_calls == 0
    assert single_ledger_calls[-1] is ledger_changes

    # 4. add_task_query: first save is full (task_queries changed), second save is single-task
    writes.clear()
    full_calls = 0
    manager.add_task_query(
        "small",
        TaskQuery(
            task_query_id="q-single-1",
            parent_task_id="small",
            query_type=MessageMetaType.REQUEST,
            message="Need clarification",
            timestamp="2026-12-15T00:02:00+00:00",
        ),
    )
    assert full_calls == 1
    assert writes[0][1] is True
    assert writes[-1][1] is False
    assert {key for section, key in writes[-1][0] if section == "tasks"} == {"small"}

    # 5. Terminalization record updates use single-task save without writing "large"
    from custom_messages.contracts.runtime_snapshot_v3 import TaskTerminalizationRecord

    writes.clear()
    full_calls = 0
    small_info = manager.get_task_info("small")
    assert small_info is not None
    small_info.state = ProgressState.COMPLETED
    term_record = TaskTerminalizationRecord(
        task_id="small",
        terminal_state=ProgressState.COMPLETED,
        timestamp="2026-12-15T00:03:00+00:00",
    )
    manager.execution_state.terminalization_records["small"] = term_record
    manager._persist_terminalization_record(term_record, context="turn_finalized")
    assert full_calls == 0
    assert len(writes) == 1
    assert writes[0][1] is False
    assert {key for section, key in writes[0][0] if section == "tasks"} == {"small"}
    assert ("terminalization_records", "small") in writes[0][0]

    # Stored snapshot decodes cleanly with all single-task updates and untouched 500 KB task
    stored = decode_runtime_snapshot(
        repo.load_task_runtime_by_owner(manager.identity.owner_agent_id)[0].runtime_state_json
    )
    by_id = {item.task_id: item for item in stored.tasks}
    assert by_id["small"].task.task_plan == "Focused single-task plan"
    assert by_id["small"].custody_token == 2
    assert by_id["small"].custody_sequence == 4
    assert by_id["small"].fail_stale_on_custody_confirmed is True
    assert by_id["small"].state == ProgressState.COMPLETED
    assert "small" in stored.terminalization_records
    assert len(by_id["large"].task.execution_history[0].summary) == 500_000


def test_single_task_save_falls_back_to_full_save_with_warning_on_non_task_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from custom_messages.contracts.runtime_snapshot_v3 import TaskTerminalizationRecord
    from custom_messages.enums import ProgressState

    manager = _make_single_task_test_manager(tmp_path)
    repo = manager.runtime_state_store._repository
    orig_full = repo.save_task_runtime
    orig_single = repo.save_task_runtime_task
    full_calls = 0
    single_calls = 0

    def observe_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return orig_full(*args, **kwargs)

    def observe_single(*args, **kwargs):
        nonlocal single_calls
        single_calls += 1
        return orig_single(*args, **kwargs)

    monkeypatch.setattr(repo, "save_task_runtime", observe_full)
    monkeypatch.setattr(repo, "save_task_runtime_task", observe_single)

    # (a) Header drift (task_queue mutated without a full save)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        manager.task_state.task_queue.append("small")
        manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert full_calls == 1 and single_calls == 0
    assert any(
        "event=single_task_save_fell_back" in rec.message and "section=header" in rec.message
        for rec in caplog.records
    )

    # (b) Immutable non-task section drift (runtime_resume_directives mutated)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        manager.task_state.runtime_resume_directives["small"] = "resume note"
        manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert full_calls == 2 and single_calls == 0
    assert any(
        "event=single_task_save_fell_back" in rec.message
        and "section=runtime_resume_directives" in rec.message
        for rec in caplog.records
    )

    # (c) Link deletion (task_to_plan_id key removed when plans are enabled)
    from dataclasses import replace

    monkeypatch.setattr(
        manager.runtime_snapshot_coordinator,
        "operations",
        replace(manager.runtime_snapshot_coordinator.operations, plans_enabled=lambda: True),
    )
    manager.plan_state.task_to_plan_id["small"] = "plan-1"
    manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert single_calls == 1  # inserting a link stays single-task!
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        manager.plan_state.task_to_plan_id.pop("small")
        manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert full_calls == 3 and single_calls == 1
    assert any(
        "event=single_task_save_fell_back" in rec.message
        and "section=task_to_plan_id" in rec.message
        for rec in caplog.records
    )

    # (d) Terminalization record deleted for target task -> falls back to full save
    small_info = manager.get_task_info("small")
    assert small_info is not None
    small_info.state = ProgressState.COMPLETED
    manager.execution_state.terminalization_records["small"] = TaskTerminalizationRecord(
        task_id="small",
        terminal_state=ProgressState.COMPLETED,
        timestamp="2026-12-15T00:05:00+00:00",
    )
    manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert single_calls == 2  # adding target task's terminalization record stays single-task!
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        manager.execution_state.terminalization_records.pop("small")
        manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert full_calls == 4 and single_calls == 2
    assert any(
        "event=single_task_save_fell_back" in rec.message
        and "section=terminalization_records" in rec.message
        and "drifted_task_id=small" in rec.message
        for rec in caplog.records
    )


def test_single_task_save_verification_mode_catches_unpersisted_other_task_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from custom_agents import task_manager_runtime_snapshots as snap_mod
    from custom_messages.contracts.task_v1 import TaskHistoryEntry

    manager = _make_single_task_test_manager(tmp_path)
    monkeypatch.setattr(snap_mod, "VERIFY_SINGLE_TASK_SAVES", True)

    # Deliberately mutate an unrelated task in memory without persisting it;
    # saving only "small" must fail verification immediately and record the failure.
    large_info = manager.get_task_info("large")
    assert large_info is not None
    large_info.task.execution_history.append(TaskHistoryEntry(summary="unpersisted mutation"))
    with pytest.raises(AssertionError, match="Single-task save verification record mismatch"):
        manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    recorded = snap_mod.consume_single_task_verify_failures()
    assert len(recorded) == 1
    assert "('tasks', 'large')" in recorded[0]


def test_single_task_save_verification_records_failure_even_when_terminalization_helper_catches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """C51: _persist_terminalization_record catches non-custody exceptions, so verification
    must still record the mismatch for the autouse teardown fixture to fail the test."""
    from custom_agents import task_manager_runtime_snapshots as snap_mod
    from custom_messages.contracts.runtime_snapshot_v3 import TaskTerminalizationRecord
    from custom_messages.contracts.task_v1 import TaskHistoryEntry
    from custom_messages.enums import ProgressState

    manager = _make_single_task_test_manager(tmp_path)
    monkeypatch.setattr(snap_mod, "VERIFY_SINGLE_TASK_SAVES", True)

    small_info = manager.get_task_info("small")
    large_info = manager.get_task_info("large")
    assert small_info is not None and large_info is not None
    small_info.state = ProgressState.COMPLETED
    term_record = TaskTerminalizationRecord(
        task_id="small",
        terminal_state=ProgressState.COMPLETED,
        timestamp="2026-12-15T00:05:00+00:00",
    )
    manager.execution_state.terminalization_records["small"] = term_record
    manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)

    # Unsaved mutation on another task followed by _persist_terminalization_record:
    # helper swallows AssertionError, but the module failure list captures it.
    large_info.task.execution_history.append(TaskHistoryEntry(summary="unsaved drift"))
    term_record.turn_finalized = True
    manager._persist_terminalization_record(term_record, context="turn_finalized")
    recorded = snap_mod.consume_single_task_verify_failures()
    assert len(recorded) == 1
    assert "('tasks', 'large')" in recorded[0]


def test_failed_save_clears_digests_so_next_single_task_save_writes_other_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """C52: After a failed full save or failed persist_task_history, the next single_task=True
    request takes the full save path so unsaved changes on other tasks are not left behind."""
    from custom_messages.contracts.task_v1 import TaskHistoryEntry

    manager = _make_single_task_test_manager(tmp_path)
    repo = manager.runtime_state_store._repository
    orig_full = repo.save_task_runtime
    orig_single = repo.save_task_runtime_task
    fail_next_full = {"flag": True}
    full_calls = 0

    def flaky_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        if fail_next_full["flag"]:
            fail_next_full["flag"] = False
            raise RuntimeError("database is locked")
        return orig_full(*args, **kwargs)

    monkeypatch.setattr(repo, "save_task_runtime", flaky_full)

    # 1. Unsaved mutation on "large" + failed full save -> next single_task=True for "small"
    # must take the full path and persist "large".
    large_info = manager.get_task_info("large")
    small_info = manager.get_task_info("small")
    assert large_info is not None and small_info is not None
    large_info.task.execution_history.append(TaskHistoryEntry(summary="survived failed full save"))
    with pytest.raises(RuntimeError, match="database is locked"):
        manager.runtime_snapshot_coordinator._persist_runtime_state()
    small_info.task.task_plan = "updated after failure"
    manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert full_calls == 2

    stored = decode_runtime_snapshot(
        repo.load_task_runtime_by_owner(manager.identity.owner_agent_id)[0].runtime_state_json
    )
    by_id = {item.task_id: item for item in stored.tasks}
    assert by_id["large"].task.execution_history[-1].summary == "survived failed full save"
    assert by_id["small"].task.task_plan == "updated after failure"

    # 2. Failed persist_task_history also clears digests so next single_task=True does a full save.
    fail_next_single = {"flag": True}

    def flaky_single(*args, **kwargs):
        if fail_next_single["flag"]:
            fail_next_single["flag"] = False
            raise RuntimeError("transient history lock")
        return orig_single(*args, **kwargs)

    monkeypatch.setattr(repo, "save_task_runtime_task", flaky_single)
    large_info.task.execution_history.append(TaskHistoryEntry(summary="survived failed history save"))
    with pytest.raises(RuntimeError, match="transient history lock"):
        manager.runtime_snapshot_coordinator.persist_task_history("large")
    full_calls_before = full_calls
    manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert full_calls == full_calls_before + 1
    stored_after_history = decode_runtime_snapshot(
        repo.load_task_runtime_by_owner(manager.identity.owner_agent_id)[0].runtime_state_json
    )
    by_id_after = {item.task_id: item for item in stored_after_history.tasks}
    assert by_id_after["large"].task.execution_history[-1].summary == "survived failed history save"

    # 3. C56: A full save refused with CustodyStore.DEFERRED_MESSAGES also clears digests
    # so the next single_task=True save takes the full path and flushes "large".
    from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

    fail_next_deferred = {"flag": True}

    def flaky_deferred_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        if fail_next_deferred["flag"]:
            fail_next_deferred["flag"] = False
            raise RuntimeCustodyLost(
                manager.identity.owner_agent_id or "owner",
                CustodyStore.DEFERRED_MESSAGES,
            )
        return orig_full(*args, **kwargs)

    monkeypatch.setattr(repo, "save_task_runtime", flaky_deferred_full)
    monkeypatch.setattr(repo, "save_task_runtime_task", orig_single)
    large_info.task.execution_history.append(
        TaskHistoryEntry(summary="survived deferred custody refusal")
    )
    with pytest.raises(RuntimeCustodyLost) as exc_deferred:
        manager.runtime_snapshot_coordinator._persist_runtime_state()
    assert exc_deferred.value.store is CustodyStore.DEFERRED_MESSAGES
    full_calls_before_deferred = full_calls
    manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="small", single_task=True)
    assert full_calls == full_calls_before_deferred + 1
    stored_after_deferred = decode_runtime_snapshot(
        repo.load_task_runtime_by_owner(manager.identity.owner_agent_id)[0].runtime_state_json
    )
    by_id_deferred = {item.task_id: item for item in stored_after_deferred.tasks}
    assert (
        by_id_deferred["large"].task.execution_history[-1].summary
        == "survived deferred custody refusal"
    )


def test_datetime_in_blocker_serializes_for_digests_without_breaking_saves(tmp_path: Path):
    """C53: Values pydantic_core.to_jsonable_python supports (such as datetime inside a blocker)
    must never make a committed full save or subsequent single-task save raise TypeError."""
    from datetime import datetime, timezone

    manager = _make_single_task_test_manager(tmp_path)
    dt = datetime(2026, 12, 15, 12, 30, 0, tzinfo=timezone.utc)
    manager.task_state.human_interaction_blockers["small"] = {
        "kind": "wait",
        "created_at": dt,
    }
    manager.runtime_snapshot_coordinator._persist_runtime_state()
    manager.set_task_plan("small", task_plan="after datetime blocker", log_history=False)

    repo = manager.runtime_state_store._repository
    stored = decode_runtime_snapshot(
        repo.load_task_runtime_by_owner(manager.identity.owner_agent_id)[0].runtime_state_json
    )
    assert stored.human_interaction_blockers["small"]["created_at"] == "2026-12-15T12:30:00Z"
    by_id = {item.task_id: item for item in stored.tasks}
    assert by_id["small"].task.task_plan == "after datetime blocker"


def test_single_task_save_call_sites_match_audited_allow_list():
    """C55/C57: Pin every production call site opting into single_task=True (directly or via
    _persist_terminalization_record's default) and reject unlisted non-literal single_task flags."""
    import ast
    from collections import Counter

    repo_root = Path(__file__).resolve().parents[1]
    excluded_top_dirs = {"tests", "scripts", "target", "rust", "docs"}
    direct_true_sites: set[tuple[str, str]] = set()
    non_literal_sites: set[tuple[str, str]] = set()
    term_record_single_task_calls: Counter[tuple[str, str]] = Counter()

    def _is_bool_constant(node: ast.AST | None, expected: bool) -> bool:
        return isinstance(node, ast.Constant) and node.value is expected

    for path in sorted(repo_root.rglob("*.py")):
        rel_parts = path.relative_to(repo_root).parts
        # Dot folders are never project code: CI keeps a scanner's packages in .ci-skillspector.
        if rel_parts[0].startswith(".") or rel_parts[0] in excluded_top_dirs:
            continue
        rel = path.relative_to(repo_root).as_posix()
        source = path.read_text(encoding="utf-8")
        # Every recorded site names one of these, and parsing all files took over two minutes in CI.
        if "single_task" not in source and "_persist_terminalization_record" not in source:
            continue
        tree = ast.parse(source, filename=rel)

        class _Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.stack: list[str] = []

            def _check_func_defaults(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                pos_args = list(node.args.posonlyargs) + list(node.args.args)
                pos_defaults = list(node.args.defaults)
                for arg, default in zip(pos_args[len(pos_args) - len(pos_defaults) :], pos_defaults):
                    if arg.arg == "single_task" and _is_bool_constant(default, True):
                        direct_true_sites.add((rel, ".".join(self.stack)))
                for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if arg.arg == "single_task" and _is_bool_constant(default, True):
                        direct_true_sites.add((rel, ".".join(self.stack)))

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.stack.append(node.name)
                self._check_func_defaults(node)
                self.generic_visit(node)
                self.stack.pop()

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self.stack.append(node.name)
                self._check_func_defaults(node)
                self.generic_visit(node)
                self.stack.pop()

            def visit_Call(self, node: ast.Call) -> None:
                loc = (rel, ".".join(self.stack) or "<module>")
                single_task_kw = next((kw for kw in node.keywords if kw.arg == "single_task"), None)
                if single_task_kw is not None:
                    if _is_bool_constant(single_task_kw.value, True):
                        direct_true_sites.add(loc)
                    elif not _is_bool_constant(single_task_kw.value, False):
                        non_literal_sites.add(loc)
                callee_name = (
                    node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else node.func.id
                    if isinstance(node.func, ast.Name)
                    else None
                )
                if callee_name == "_persist_terminalization_record":
                    if single_task_kw is None or not _is_bool_constant(single_task_kw.value, False):
                        term_record_single_task_calls[loc] += 1
                self.generic_visit(node)

        _Visitor().visit(tree)

    expected_direct_true = {
        ("custom_agents/task_manager.py", "set_task_plan"),
        ("custom_agents/task_manager.py", "add_task_query"),
        ("custom_agents/task_manager.py", "confirm_protocol1_custody"),
        ("custom_agents/task_manager.py", "advance_protocol1_custody_sequence"),
        ("custom_agents/task_manager.py", "mark_protocol1_awaiting_custody"),
        ("custom_agents/task_manager.py", "mark_protocol1_stale_on_confirm"),
        ("custom_agents/task_manager_terminalization.py", "_save_completed_task"),
        ("custom_agents/task_manager_terminalization.py", "_persist_terminalization_record"),
        (
            "custom_agents/task_message_runtime.py",
            "finalize_confirmed_pool_root_task._apply_admitted_root",
        ),
    }
    expected_forwarding_sites = {
        ("custom_agents/task_manager_runtime_snapshots.py", "_persist_runtime_state"),
        ("custom_agents/task_manager_terminalization.py", "_persist_terminalization_record"),
    }
    expected_term_record_calls = Counter(
        {
            ("custom_agents/task_manager_terminalization.py", "_run_pending_non_archive_effects"): 1,
            ("custom_agents/task_manager_terminalization.py", "_can_archive_while_awaiting_custody"): 2,
            ("custom_agents/task_manager_terminalization.py", "_can_proceed_to_archive"): 3,
            ("custom_agents/task_manager_terminalization.py", "_finish_terminal_effects"): 1,
            ("custom_agents/task_manager_terminalization.py", "mark_terminal_turn_finalized"): 1,
            ("custom_agents/task_manager_terminalization.py", "mark_terminal_requester_notified"): 1,
        }
    )
    assert direct_true_sites == expected_direct_true
    assert non_literal_sites == expected_forwarding_sites
    assert term_record_single_task_calls == expected_term_record_calls


def test_single_task_save_partial_takeover_keeps_owned_task_and_rejects_taken_over_task(
    tmp_path: Path,
):
    """C02: When another agent takes over task B while A remains owned, a single-task save of A
    succeeds and keeps A, while the next single-task save touching B raises RuntimeCustodyLost
    with lost_task_ids == ('large',) and drops only B."""
    from dataclasses import replace
    from datetime import datetime, timedelta, timezone
    from uuid import uuid4

    from custom_agents.task_manager import (
        advance_protocol1_custody_sequence,
        confirm_protocol1_custody,
    )
    from storage.runtime_custody import RuntimeCustodyLost
    from storage.team_custody_repository import (
        CommandOutcome,
        NewTaskCustodyRequest,
        TeamCustodyRepository,
    )

    manager = _make_single_task_test_manager(tmp_path)
    owner = manager.identity.owner_agent_id
    team_id = manager.identity.team_id
    assert owner and team_id
    other_holder = owner + "_taker"
    now = datetime.now(timezone.utc)
    custody_repo = TeamCustodyRepository(manager.storage_settings)

    for idx, tid in enumerate(("small", "large"), start=1):
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=team_id,
                task_id=tid,
                root_task_id=tid,
                parent_task_id=None,
                request_id=f"req_{tid}",
                task_number=idx,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Worker",
                dispatch_message_id=f"msg_{tid}",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=now + timedelta(hours=1),
                now=now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead_1",
                sender_session_role="lead",
            )
        )
        claim = custody_repo.process_claim(
            team_id=team_id,
            task_id=tid,
            claimant_agent_id=owner,
            claimant_runtime_id="rt_owner",
            claimant_agent_type="Worker",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Worker"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=now + timedelta(seconds=1),
        )
        assert claim.decision == "confirmed"
        assert confirm_protocol1_custody(
            manager,
            tid,
            custody_token=1,
            sequence=1,
            custody_window={"seconds": 300},
            ensure_protocol1_custody=True,
        )

    # Reassign ONLY "large" (task B) to other_holder and remove it from owner's saved row.
    decided = custody_repo.decide_custody_reassign(
        team_id=team_id,
        task_id="large",
        seen_custody_token=1,
        target_kind="agent",
        target_id=other_holder,
        new_holder_runtime_id="rt_other",
        new_holder_agent_type="Worker",
        new_holder_session_id="sess_other",
        new_custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now + timedelta(seconds=2),
        command_outcome=CommandOutcome(
            team_id=team_id,
            retry_key=f"rk_{uuid4().hex}",
            person_id="p_admin",
            kind="custody.decide",
            body_digest="bd_1",
            now=now + timedelta(seconds=2),
            reply_for=lambda r: r,
        ),
    )
    assert decided.record is not None and decided.record.holder_agent_id == other_holder

    from custom_agents.runtime_snapshot_codec import extract_remaining_snapshot

    repo = manager.runtime_state_store._repository
    source_row = repo.load_task_runtime_by_owner(owner)[0]
    remaining_snap = extract_remaining_snapshot(
        decode_runtime_snapshot(source_row.runtime_state_json),
        removed_task_ids={"large"},
        plans_enabled=False,
        objectives_enabled=False,
    )
    assert remaining_snap is not None
    repo.commit_incremental_task_adoption(
        source=source_row,
        remaining_source=replace(
            source_row,
            runtime_state_json=json.dumps(remaining_snap.model_dump(mode="json")),
        ),
        replacement=None,
        adopted_task_ids=("large",),
        expect_replacement_existing=False,
    )

    # Single-task save of A ("small") succeeds and keeps A intact (even with verification enabled).
    assert advance_protocol1_custody_sequence(manager, "small", sequence=2)
    assert manager.get_task_info("small") is not None
    stored_after_a = decode_runtime_snapshot(repo.load_task_runtime_by_owner(owner)[0].runtime_state_json)
    assert [t.task_id for t in stored_after_a.tasks] == ["small"]
    assert stored_after_a.tasks[0].custody_sequence == 2

    # Next single-task save touching B ("large") raises RuntimeCustodyLost for ONLY ("large",)
    # and drops only B from memory while keeping A intact.
    with pytest.raises(RuntimeCustodyLost) as exc_info:
        advance_protocol1_custody_sequence(manager, "large", sequence=2)
    assert exc_info.value.lost_task_ids == ("large",)
    assert manager.get_task_info("large") is None
    assert manager.get_task_info("small") is not None

    # A remains writable cleanly after B was dropped.
    assert advance_protocol1_custody_sequence(manager, "small", sequence=3)
    stored_final = decode_runtime_snapshot(repo.load_task_runtime_by_owner(owner)[0].runtime_state_json)
    assert [t.task_id for t in stored_final.tasks] == ["small"]
    assert stored_final.tasks[0].custody_sequence == 3


def test_single_task_save_partial_takeover_does_not_resurrect_adopted_link_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F2: On TeamArchitect (plans_enabled=True, objectives_enabled=True), adopting task B away
    and then saving task A via save_task_runtime_task must NOT resurrect B's task_plan_links,
    task_objective_links, or plan_objective_links in storage."""
    from dataclasses import replace

    from custom_agents.runtime_snapshot_codec import extract_remaining_snapshot

    manager = _make_single_task_test_manager(tmp_path)
    owner = manager.identity.owner_agent_id
    assert owner
    manager.set_owner_identity(owner, "TeamArchitect", manager.identity.team_id, "TeamArchitect")
    assert manager.runtime_snapshot_coordinator.operations.plans_enabled() is True
    assert manager.runtime_snapshot_coordinator.operations.objectives_enabled() is True

    manager.plan_state.task_to_plan_id["small"] = "plan_a"
    manager.plan_state.task_to_plan_id["large"] = "plan_b"
    manager.objective_state.task_to_objective_id["small"] = "obj_a"
    manager.objective_state.task_to_objective_id["large"] = "obj_b"
    manager.objective_state.plan_to_objective_id["plan_a"] = "obj_a"
    manager.objective_state.plan_to_objective_id["plan_b"] = "obj_b"
    manager.runtime_snapshot_coordinator._persist_runtime_state()

    repo = manager.runtime_state_store._repository
    source_row = repo.load_task_runtime_by_owner(owner)[0]
    remaining_snap = extract_remaining_snapshot(
        decode_runtime_snapshot(source_row.runtime_state_json),
        removed_task_ids={"large"},
        plans_enabled=True,
        objectives_enabled=True,
    )
    assert remaining_snap is not None
    assert remaining_snap.task_to_plan_id == {"small": "plan_a"}
    assert remaining_snap.task_to_objective_id == {"small": "obj_a"}
    assert remaining_snap.plan_to_objective_id == {"plan_a": "obj_a"}

    repo.commit_incremental_task_adoption(
        source=source_row,
        remaining_source=replace(
            source_row,
            runtime_state_json=json.dumps(remaining_snap.model_dump(mode="json")),
        ),
        replacement=None,
        adopted_task_ids=("large",),
        expect_replacement_existing=False,
    )

    single_calls = 0
    full_calls = 0
    orig_single = repo.save_task_runtime_task
    orig_full = repo.save_task_runtime

    def _spy_single(*args, **kwargs):
        nonlocal single_calls
        single_calls += 1
        return orig_single(*args, **kwargs)

    def _spy_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return orig_full(*args, **kwargs)

    monkeypatch.setattr(repo, "save_task_runtime_task", _spy_single)
    monkeypatch.setattr(repo, "save_task_runtime", _spy_full)

    # Manager's in-memory dicts still carry stale link entries for "large" until it touches "large".
    # Trigger a single-task save for "small" (with UA_VERIFY_SINGLE_TASK_SAVES=1 active in conftest).
    manager.set_task_plan("small", task_plan="Focused plan after partial takeover", log_history=False)
    assert single_calls == 1
    assert full_calls == 0

    stored_after_a = decode_runtime_snapshot(repo.load_task_runtime_by_owner(owner)[0].runtime_state_json)
    assert [t.task_id for t in stored_after_a.tasks] == ["small"]
    assert stored_after_a.task_to_plan_id == {"small": "plan_a"}
    assert stored_after_a.task_to_objective_id == {"small": "obj_a"}
    assert stored_after_a.plan_to_objective_id == {"plan_a": "obj_a"}

    # Even if a second single-task write happens on "small", B's links remain absent.
    manager.set_task_plan("small", task_plan="Second focused plan after partial takeover", log_history=False)
    assert single_calls == 2
    assert full_calls == 0
    stored_final = decode_runtime_snapshot(repo.load_task_runtime_by_owner(owner)[0].runtime_state_json)
    assert stored_final.task_to_plan_id == {"small": "plan_a"}
    assert stored_final.task_to_objective_id == {"small": "obj_a"}
    assert stored_final.plan_to_objective_id == {"plan_a": "obj_a"}
