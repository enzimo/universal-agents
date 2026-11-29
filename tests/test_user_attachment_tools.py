from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.runtime_context import _agent_ctx
from custom_tools.user_attachment_tools import inspect_user_attachment
from storage.config import resolve_storage_settings
from tests.change_approval_support import use_signed_contexts
from tests.task_work_support import set_agent_ref


class _MemoryBlobStore:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self._payloads = payloads

    async def get(self, ref: dict[str, Any], *, max_bytes: int | None = None) -> bytes:
        del max_bytes
        return self._payloads[str(ref["sha256"])]


def _attachment(
    path: Path, *, content_type: str = "text/plain", kind: str = "document"
) -> tuple[UserTaskAttachment, _MemoryBlobStore]:
    data = path.read_bytes() if path.exists() else b""
    att = UserTaskAttachment(
        attachment_id="att_test",
        filename=path.name,
        content_type=content_type,
        kind=kind,  # type: ignore[arg-type]
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        storage_refs=[],
    ).to_blob_attachment()
    blob_ref = att.blob_ref()
    assert blob_ref is not None
    return att, _MemoryBlobStore({str(blob_ref["sha256"]): data})


def _payload(result: dict) -> dict:
    return json.loads(result["content"][0]["text"])


ATTACHMENT_TEAM = "team_attachments"


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    use_signed_contexts(monkeypatch)


def _set_person_agent(
    attachment: UserTaskAttachment,
    layout,
    person: str,
    *,
    blob_store: Any = None,
) -> None:
    """An agent whose task works for ``person`` inside an instance layout."""

    task = Task(
        task_id="task_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Process the attachment.",
        attachments=[attachment],
    )
    from tests.broker_access_support import signed_task_token

    # The person comes only from the gateway-signed task context.
    signed = signed_task_token(person, team_id=ATTACHMENT_TEAM, roles=("member",), root_task_id="task_1")
    meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=person, task_context=signed))
    task_manager = SimpleNamespace(
        operations_runtime=TaskOperationRuntime(),
        current_task_id="task_1",
        get_task_info=lambda task_id: (
            SimpleNamespace(task=task, meta=meta) if task_id == "task_1" else None
        ),
        # The task is its own request: no plan-step, recovery or delegation links.
        resolve_root_task_id=lambda task_id: task_id,
        storage_settings=resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(layout.root / "manager.db")}}
        ),
    )
    set_agent_ref(
        SimpleNamespace(
            team_id=ATTACHMENT_TEAM,
            authorization_config={"enabled": False},
            task_manager=task_manager,
            instance_root=str(layout.root),
            workspace_dir=str(layout.workspaces_dir),
            _blob_store=blob_store,
            test_task_id="task_1",  # the tool calls are this task's turn
        )
    )


def test_upload_is_copied_into_the_persons_folder_for_processing(tmp_path: Path) -> None:
    from runtime_settings.instance_layout import InstanceLayout

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    upload = layout.uploads_dir / "session_1" / "report.csv"
    upload.parent.mkdir(parents=True)
    upload.write_text("a,b\n1,2\n", encoding="utf-8")
    att, blob_store = _attachment(upload)
    _set_person_agent(att, layout, "alice", blob_store=blob_store)
    try:
        copied = _payload(
            inspect_user_attachment._tool_func(attachment_id="att_test", copy_to_workspace=True)
        )
        by_path = inspect_user_attachment._tool_func(path=str(upload))
    finally:
        _agent_ctx.set(None)

    target = layout.person_dir("alice") / "uploads" / "att_test_report.csv"
    assert copied["workspace_path"] == str(target)
    assert target.read_text(encoding="utf-8") == "a,b\n1,2\n"
    # Shell-reachable tools cannot open the upload store itself by path.
    assert by_path["status"] == "error"
    assert "closed to agent tools" in _payload(by_path)["error"]


def test_copy_to_workspace_needs_an_attachment_id(tmp_path: Path) -> None:
    from runtime_settings.instance_layout import InstanceLayout

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    note = layout.person_dir("alice") / "note.txt"
    note.parent.mkdir(parents=True)
    note.write_text("hello", encoding="utf-8")
    att, blob_store = _attachment(note)
    _set_person_agent(att, layout, "alice", blob_store=blob_store)
    try:
        result = inspect_user_attachment._tool_func(path="note.txt", copy_to_workspace=True)
    finally:
        _agent_ctx.set(None)

    assert result["status"] == "error"
    assert "needs an attachment_id" in _payload(result)["error"]
