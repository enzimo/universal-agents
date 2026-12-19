import logging
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from tests.runtime_snapshot_fixtures import seed_deferred, snapshot_json

from storage.config import resolve_storage_settings
from storage.runtime_state_repository import create_runtime_state_repository


def test_runtime_task_cancellation_is_durable_and_team_scoped(
    tmp_path: Path,
) -> None:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    repo = create_runtime_state_repository(settings, logger=logging.getLogger("test"))
    cancelled_at = datetime.now(timezone.utc).isoformat()

    repo.record_task_cancellations(
        team_id="team_1",
        root_task_id="task_root",
        task_ids=["task_root", "task_child", "task_child"],
        canonical_user_id="user_1",
        command_id="runtime_work_command_1",
        reason="Operator stop.",
        cancelled_at=cancelled_at,
    )

    child = repo.get_task_cancellation(team_id="team_1", task_id="task_child")
    assert child is not None
    assert child.root_task_id == "task_root"
    assert child.canonical_user_id == "user_1"
    assert child.command_id == "runtime_work_command_1"
    assert child.cancelled_at == cancelled_at
    assert repo.get_task_cancellation(team_id="team_2", task_id="task_child") is None


@pytest.mark.parametrize("state_kind", ["task_runtime", "deferred_messages"])
def test_recovery_commit_failure_preserves_the_original_snapshot(tmp_path, monkeypatch, state_kind):
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "runtime.db")}})
    repo = create_runtime_state_repository(settings)
    if state_kind == "task_runtime":
        repo.save_task_runtime(
            owner_agent_id="original", owner_agent_name="Original", team_id="team",
            owner_named_agent_type="Worker", runtime_state_json=snapshot_json(), expect_existing=False,
        )
    else:
        seed_deferred(repo, "original", "work")
    load = getattr(repo, f"load_{state_kind}_by_owner")
    sources = load("original")
    replacement = replace(sources[0], owner_agent_id="replacement")
    with monkeypatch.context() as patcher:
        if state_kind == "task_runtime":
            original_delete = repo._delete_task_runtime_rows_with_connection

            def fail_after_delete(*args):
                original_delete(*args)
                raise RuntimeError("crash before replacement insert")

            patcher.setattr(repo, "_delete_task_runtime_rows_with_connection", fail_after_delete)
        else:
            original_connect = repo._connect

            class _CrashBeforeInsertConn:
                def __init__(self, inner):
                    self._inner = inner
                    self._deleted = False

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._inner.__exit__(exc_type, exc, tb)

                def execute(self, sql, params=()):
                    if "DELETE FROM agent_deferred_messages" in sql:
                        res = self._inner.execute(sql, params)
                        self._deleted = True
                        return res
                    if self._deleted and "INSERT INTO agent_deferred_messages" in sql:
                        raise RuntimeError("crash before replacement insert")
                    return self._inner.execute(sql, params)

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            patcher.setattr(repo, "_connect", lambda: _CrashBeforeInsertConn(original_connect()))
        with pytest.raises(RuntimeError, match="crash before"):
            getattr(repo, f"commit_{state_kind}_recovery")(sources=sources, replacement=replacement)
    assert load("original") == sources
    assert load("replacement") == []
    getattr(repo, f"commit_{state_kind}_recovery")(sources=sources, replacement=replacement)
    assert load("original") == []
    assert len(load("replacement")) == 1
