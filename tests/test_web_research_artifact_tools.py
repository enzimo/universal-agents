from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.task_work_support import bind_task, set_agent_ref
from ua_kernel.instance_layout import InstanceLayout


class _FakeTaskManager:
    current_task_id = "task_web_test"

    def get_task_info(self, task_id: str):
        return SimpleNamespace(meta=SimpleNamespace(conversation_id="conversation_test"))


class _FakeAgent:
    """An agent in an instance layout whose current task works for no person.

    Authorization is off (single-person mode), so only the folder rules apply.
    """

    authorization_config = {"enabled": False}

    instance_root: str
    workspace_dir: str
    team_id = "team_test"
    id = "agent_web_test"
    named_agent_type = "WebResearchAgent"
    task_manager = _FakeTaskManager()
    test_task_id = _FakeTaskManager.current_task_id  # the tool calls are this task's turn

    def __init__(self, layout: InstanceLayout) -> None:
        self.instance_root = str(layout.root)
        self.workspace_dir = str(layout.workspaces_dir)


@pytest.fixture
def layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    yield layout
    set_agent_ref(None)


def _task_research_dir(layout: InstanceLayout) -> Path:
    """Research files of the fake task: the task's own folder, then research/.

    Work for no person keeps them in ``workspaces/agents/research``.
    """

    from custom_messages.research_names import task_folder_name

    return layout.person_research_dir(None) / task_folder_name("task_web_test")


def _payload(result):
    return json.loads(result["content"][0]["text"])


def test_web_artifact_inspect_bounds_reads_and_rejects_non_artifact_paths(tmp_path, layout):
    from custom_tools.web_research_artifact_tools import web_artifact_inspect

    set_agent_ref(_FakeAgent(layout))
    artifact = _task_research_dir(layout) / "artifact" / "page.md"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("\n".join(f"line {index} needle" for index in range(50)), encoding="utf-8")

    stat = _payload(web_artifact_inspect(str(artifact), action="stat"))
    assert stat["file_bytes"] > 0
    assert stat["line_count"] == 50

    grep = _payload(web_artifact_inspect(str(artifact), action="grep", query="needle", max_lines=3, max_chars=100))
    assert grep["status"] == "success"
    assert len(grep["matches"]) <= 3
    assert grep["truncated"] is True

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    rejected = _payload(web_artifact_inspect(str(outside), action="head"))
    assert rejected["failure_reason"] == "path_outside_artifacts"

    # A file in the task's folder but outside its research folder is refused too.
    workspace_file = layout.agents_dir / "notes.txt"
    workspace_file.write_text("not research", encoding="utf-8")
    rejected = _payload(web_artifact_inspect(str(workspace_file), action="head"))
    assert rejected["failure_reason"] == "path_outside_artifacts"


def _plant_research_link(layout: InstanceLayout) -> Path:
    """Replace the task's research folder with a link to the control folder, as sandboxed code could."""

    research = layout.person_research_dir(None)
    if research.exists():
        shutil.rmtree(research)
    research.parent.mkdir(parents=True, exist_ok=True)
    research.symlink_to(layout.control_dir, target_is_directory=True)
    return research


def test_a_planted_research_link_does_not_expose_control_files(layout):
    from custom_tools.web_research_artifact_tools import web_artifact_inspect

    set_agent_ref(_FakeAgent(layout))
    secret = layout.control_dir / "secret.txt"
    secret.write_text("control secret", encoding="utf-8")
    _plant_research_link(layout)

    for requested in (str(secret), str(layout.person_research_dir(None) / "secret.txt")):
        payload = _payload(web_artifact_inspect(requested, action="head"))
        assert payload["status"] == "failed"
        assert "control secret" not in json.dumps(payload)


def test_a_planted_research_link_does_not_redirect_research_writes(layout):
    from custom_tools import web_research_artifact_tools as tools
    from ua_kernel.ports.folder_sandbox import PathPolicyError

    set_agent_ref(_FakeAgent(layout))
    _plant_research_link(layout)

    with pytest.raises(PathPolicyError):
        tools._create_artifact_dir("search", "query")
    assert list(layout.control_dir.iterdir()) == []


def test_research_writes_refuse_a_link_swapped_in_after_the_folder_was_made(layout):
    from custom_tools import web_research_artifact_tools as tools
    from ua_kernel.ports.folder_sandbox import PathPolicyError

    set_agent_ref(_FakeAgent(layout))
    artifact_dir, _artifact_id, _identity = tools._create_artifact_dir("search", "query")
    target = layout.control_dir / "moved"
    target.mkdir()
    shutil.rmtree(artifact_dir)
    artifact_dir.symlink_to(target, target_is_directory=True)

    with pytest.raises(PathPolicyError):
        tools._write_text(artifact_dir / "page.md", "hello")
    assert list(target.iterdir()) == []


FIXED_STAMP = "20261016T120000Z"


def _brave_answers(monkeypatch, tools, *titles: str) -> None:
    """Answer each Brave request with the next title (the broker is faked here;
    tests/test_broker_web_tools.py runs the real one)."""

    from custom_tools.broker_web_requests import BrokerWebResponse

    pending = list(titles)

    def fake_send(method, url, **_kwargs):
        title = pending.pop(0)
        answer = {"web": {"results": [{"title": title, "url": f"https://example.com/{title}"}]}}
        return BrokerWebResponse(http_status=200, content_type="application/json", json=answer, text="", truncated=False)

    monkeypatch.setattr(tools, "send_web_request", fake_send)


def test_task_id_matching_another_tasks_folder_keeps_research_separate(layout, monkeypatch):
    from custom_tools import web_research_artifact_tools as tools
    from custom_messages.research_names import task_folder_name

    agent = _FakeAgent(layout)
    agent.task_manager = _FakeTaskManager()
    set_agent_ref(agent)
    monkeypatch.setattr(tools, "_now_stamp", lambda: FIXED_STAMP)
    _brave_answers(monkeypatch, tools, "first-task", "second-task")
    task_ids = ("Report-A", task_folder_name("Report-A"))
    assert task_ids[0] != task_ids[1]

    results = []
    for task_id in task_ids:
        agent.task_manager.current_task_id = task_id
        bind_task(task_id)  # the next call works for this task (tests.task_work_support)
        results.append(_payload(tools.brave_web_search_artifact("agent frameworks")))

    assert Path(results[0]["artifact_dir"]).parent != Path(results[1]["artifact_dir"]).parent
    for result, task_id, title in zip(results, task_ids, ("first-task", "second-task"), strict=True):
        manifest = json.loads(Path(result["files"]["manifest"]).read_text(encoding="utf-8"))
        normalized = json.loads(Path(result["files"]["normalized_json"]).read_text(encoding="utf-8"))
        assert manifest["task_id"] == task_id
        assert [item["title"] for item in normalized] == [title]
