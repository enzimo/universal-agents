from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_tools import file_access, workspace_scope
from custom_tools.path_policy import (
    PERSON_WORKSPACE_DENIED,
    PROTECTED_RUNTIME_CONTROL_DENIED,
    WORKSPACE_PATH_DENIED,
)
from custom_tools.work_report import WORK_REPORT_CSS_PATH
from tests.task_work_support import set_agent_ref
from tests.test_file_access import BINARY as CEDAR_BINARY
from tests.test_file_access import _swap_after_check
from tests.test_workspace_scope_policy import TEAM, as_person, task_agent
from tests.test_workspace_scope_policy import layout as _people_layout
from ua_kernel.instance_layout import InstanceLayout

# A trimmed stats.json (schema 1) from the coder-critic-team sample run.
WORK_REPORT_STATS = Path(__file__).parent / "fixtures" / "work_report" / "stats.json"


class _FakeTaskManager:
    current_task_id = "task_site_test"

    def get_task_info(self, task_id: str):
        if task_id != "task_site_test":
            return None
        from custom_messages.contracts.routing_v1 import GatewayContext

        return SimpleNamespace(
            meta=SimpleNamespace(
                conversation_id="conversation_site_test",
                gateway_context=GatewayContext(
                    delivery_ref="dr_site_test",
                    delivery_mode="interactive",
                ),
            )
        )


class _FakeAgent:
    team_id = "team_site_test"
    id = "agent_site_test"
    named_agent_type = "TeamArchitect"
    task_manager = _FakeTaskManager()
    test_task_id = _FakeTaskManager.current_task_id  # the tool calls are this task's turn

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = str(workspace_dir)


def _payload(result: dict) -> dict:
    return json.loads(result["content"][0]["text"])


def _record(root: Path, site_id: str) -> dict:
    """The trusted record the site host serves the page through (state/published_sites)."""

    return json.loads((root / "state" / "published_sites" / f"{site_id}.json").read_text(encoding="utf-8"))


def test_publish_single_page_site_writes_escaped_checklist_site(tmp_path: Path, monkeypatch) -> None:
    from custom_tools.single_page_site_tools import publish_single_page_site

    set_agent_ref(_FakeAgent(tmp_path))
    monkeypatch.setenv("INTERNAL_WEBSITE_BASE_URL", "http://127.0.0.1:18500")
    monkeypatch.setenv("INTERNAL_WEBSITE_SITES_DIR", "artifacts/sites")
    spec = {
        "title": "Repair <Motor>",
        "summary": "Bench **repair** guide with `safe` markdown.",
        "audience": "Owner",
        "safety_notes": ["Disconnect power first."],
        "materials": [
            {
                "name": "<script>alert(1)</script>",
                "quantity": "1",
                "notes": "Match the nameplate.",
                "required": True,
            }
        ],
        "tools": [{"name": "Multimeter", "required": True}],
        "plans": [{"title": "Prep", "description": "Make the work area safe.", "items": ["Label wires."]}],
        "steps": [
            {
                "title": "Verify zero voltage",
                "details": "Test every conductor pair with `meter`.\n\n- Line to neutral\n- Line to ground",
                "warning": "Stop if **voltage** is present.",
                "verification": "Meter reads zero.",
            }
        ],
        "assumptions": ["Small single-phase motor."],
        "resources": [
            {"label": "Manual", "url": "https://example.test/manual"},
            {"label": "Unsafe link", "url": "javascript:alert(1)"},
        ],
    }

    result = publish_single_page_site(
        json.dumps(spec),
        site_slug="../../motor repair",
        site_kind="how_to",
    )
    payload = _payload(result)

    assert result["status"] == "success"
    assert payload["status"] == "success"
    assert payload["site_url"].startswith("http://127.0.0.1:18500/docs/sites/")
    assert f"/docs/sites/{payload['site_id']}/" in payload["site_url"]
    assert "Return the exact site_url" in payload["next_step_hint"]
    assert "interactive state is saved in the browser" in payload["next_step_hint"]
    assert "Do not invent or shorten generated-site URLs" in payload["next_step_hint"]
    assert "do not wrap a bare URL in Markdown emphasis" in payload["next_step_hint"]
    assert "conv-conversation_site_test" in payload["site_id"]
    assert "Z-" in payload["site_id"]
    assert ".." not in payload["site_id"]
    # New ids end with 8 random hex characters, so page links are hard to guess.
    assert re.fullmatch(r".*-[0-9a-f]{8}", payload["site_id"])
    index_path = Path(payload["index_path"])
    html_text = index_path.read_text(encoding="utf-8")
    # Work for no person publishes into agents/sites/<site_id>/.
    assert index_path == tmp_path / "agents" / "sites" / payload["site_id"] / "index.html"
    record = _record(tmp_path, payload["site_id"])
    assert record["folder"] == f"agents/sites/{payload['site_id']}"
    assert record["owner_person_id"] is None
    assert record["files"] == {"index.html": hashlib.sha256(index_path.read_bytes()).hexdigest()}
    assert record["conversation_id"] == "conversation_site_test"
    assert record["session_key"] is None
    assert record["channel_name"] is None
    assert record["chat_id"] is None
    assert record["thread_id"] is None
    assert record["site_kind"] == "how_to"
    assert payload["site_kind"] == "how_to"
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert 'href="javascript:alert(1)"' not in html_text
    assert "<h2>Materials</h2>" in html_text
    assert "Materials To Buy" not in html_text
    assert 'data-check-key="material:0"' in html_text
    assert 'data-check-key="step:1"' in html_text
    assert "/docs/assets/ua-runtime-theme.css" in html_text
    assert "/docs/assets/static-mesh.js" in html_text
    assert "/docs/assets/appearance.js" in html_text
    assert "/docs/assets/metallic_mesh.js" in html_text
    assert "/docs/assets/chat_markdown.js" in html_text
    assert "/docs/assets/operational_ids.js" in html_text
    assert "UAWebChatMarkdown" in html_text
    assert "Audience:" not in html_text
    assert "Site:" not in html_text
    assert re.search(r"Generated: [A-Z][a-z]+ \d{1,2}, \d{4} at \d{1,2}:\d{2} [AP]M UTC", html_text)
    assert 'id="chat-popout-button"' in html_text
    assert 'aria-label="Pop out chat"' in html_text
    assert ".chat.is-popped" in html_text
    assert ".chat.is-popped .chat-copy" in html_text
    assert "body.chat-popped" in html_text
    assert 'document.body.classList.toggle("chat-popped", popped)' in html_text
    assert "justify-self: end" in html_text
    assert "justify-self: start" in html_text
    assert "setChatPopped" in html_text
    assert 'data-markdown="Bench **repair** guide with `safe` markdown."' in html_text
    assert "Test every conductor pair with `meter`." in html_text
    assert "Line to neutral" in html_text
    assert "ua-doc-static-mesh" in html_text
    assert f"/api/sites/{payload['site_id']}/chat" in html_text
    assert "mirror_to_origin" in html_text


def test_publish_single_page_site_rejects_unsafe_update_site_id(tmp_path: Path, monkeypatch) -> None:
    from custom_tools.single_page_site_tools import publish_single_page_site

    set_agent_ref(_FakeAgent(tmp_path))
    monkeypatch.setenv("INTERNAL_WEBSITE_SITES_DIR", "artifacts/sites")

    result = publish_single_page_site(
        json.dumps(
            {
                "title": "Bad Update",
                "update_site_id": "../outside",
                "steps": ["Do not write this."],
            }
        )
    )
    payload = _payload(result)

    assert result["status"] == "error"
    assert payload["failure_reason"] == "invalid_site_id"


class _InstanceAgent(_FakeAgent):
    """An agent inside a real instance layout (root, state/, workspaces/)."""

    def __init__(self, layout: InstanceLayout) -> None:
        super().__init__(layout.workspaces_dir)
        self.instance_root = str(layout.root)


def _publish_as(monkeypatch: pytest.MonkeyPatch, person: str | None, spec: dict) -> dict:
    from custom_tools.single_page_site_tools import publish_single_page_site

    # The person comes from the task's signed context in production.
    monkeypatch.setattr(workspace_scope, "task_person_id", lambda _agent: person)
    return _payload(publish_single_page_site(json.dumps(spec), site_slug="guide", site_kind="how_to"))


def test_published_page_lives_in_the_persons_folder_with_a_trusted_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    set_agent_ref(_InstanceAgent(layout))
    monkeypatch.setenv("INTERNAL_WEBSITE_BASE_URL", "http://127.0.0.1:18500")

    payload = _publish_as(monkeypatch, "alice", {"title": "Alice Guide", "steps": ["One."]})

    site_dir = layout.person_sites_dir("alice") / payload["site_id"]
    assert Path(payload["index_path"]) == site_dir / "index.html"
    assert (site_dir / "index.html").is_file()
    assert not (layout.published_sites_dir / payload["site_id"]).exists()
    record = json.loads((layout.published_sites_dir / f"{payload['site_id']}.json").read_text(encoding="utf-8"))
    assert record["owner_person_id"] == "alice"
    assert record["folder"] == f"users/alice/sites/{payload['site_id']}"
    assert record["title"] == "Alice Guide"


def test_a_page_can_be_updated_only_for_the_person_it_was_made_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    set_agent_ref(_InstanceAgent(layout))

    first = _publish_as(monkeypatch, "alice", {"title": "Alice Guide", "steps": ["Alice only."]})
    refused = _publish_as(
        monkeypatch, "bob", {"title": "Takeover", "update_site_id": first["site_id"], "steps": ["Bob was here."]}
    )
    page = (layout.person_sites_dir("alice") / first["site_id"] / "index.html").read_text(encoding="utf-8")

    assert refused["failure_reason"] == "site_not_found"
    assert "Alice only." in page
    assert "Bob was here." not in page
    assert not (layout.person_sites_dir("bob") / first["site_id"]).exists()


def test_a_link_planted_in_the_page_folder_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    set_agent_ref(_InstanceAgent(layout))
    first = _publish_as(monkeypatch, "alice", {"title": "Guide", "steps": ["One."]})
    index = layout.person_sites_dir("alice") / first["site_id"] / "index.html"
    layout.soul_path.write_text("team soul", encoding="utf-8")
    index.unlink()
    index.symlink_to(layout.soul_path)

    refused = _publish_as(monkeypatch, "alice", {"title": "Guide", "update_site_id": first["site_id"], "steps": ["Two."]})

    assert refused["failure_reason"] == "site_folder_unsafe"
    assert layout.soul_path.read_text(encoding="utf-8") == "team soul"


def test_agent_supplied_values_cannot_end_the_page_script(tmp_path: Path, monkeypatch) -> None:
    from custom_tools.single_page_site_tools import publish_single_page_site

    set_agent_ref(_FakeAgent(tmp_path))
    spec = {"title": "Safe", "session_key": "</script><script>alert(document.cookie)</script>"}

    payload = _payload(publish_single_page_site(json.dumps(spec)))
    html_text = Path(payload["index_path"]).read_text(encoding="utf-8")

    assert "<script>alert(document.cookie)</script>" not in html_text
    assert "\\u003c/script\\u003e" in html_text
    assert '"signInUrl": "/webchat"' in html_text


def _work_report_stats() -> dict:
    return json.loads(WORK_REPORT_STATS.read_text(encoding="utf-8"))


def _publish_report_as(monkeypatch: pytest.MonkeyPatch, person: str | None, spec: dict) -> dict:
    from custom_tools.single_page_site_tools import publish_single_page_site

    monkeypatch.setattr(workspace_scope, "task_person_id", lambda _agent: person)
    result = publish_single_page_site(json.dumps(spec), site_kind="report")
    payload = _payload(result)
    # Every refusal is the tool's usual error result.
    assert result["status"] == ("success" if payload["status"] == "success" else "error")
    return payload


def _article_instead_of_stats(stats: dict) -> None:
    stats.clear()
    stats["title"] = "An article, not stats"


def _instance_layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    set_agent_ref(_InstanceAgent(layout))
    return layout


def test_a_work_report_publishes_with_its_own_design_and_a_trusted_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _instance_layout(tmp_path)
    monkeypatch.setenv("INTERNAL_WEBSITE_BASE_URL", "http://127.0.0.1:18500")
    stats = _work_report_stats()

    payload = _publish_report_as(monkeypatch, "alice", stats)

    assert payload["status"] == "success"
    assert payload["site_kind"] == "report"
    assert payload["chat_enabled"] is False
    assert payload["site_url"] == f"http://127.0.0.1:18500/docs/sites/{payload['site_id']}/"
    assert "retry-failed-webhook-deliveries" in payload["site_id"]
    index_path = layout.person_sites_dir("alice") / payload["site_id"] / "index.html"
    assert Path(payload["index_path"]) == index_path
    page = index_path.read_text(encoding="utf-8")
    title = stats["run"]["title"]
    assert f"<title>{title} · work report</title>" in page
    assert f'<h1 class="title">{title}</h1>' in page
    # The report's design, with its stylesheet passed in, not the runtime theme or chat.
    assert '<html lang="en" class="cct-page">' in page
    assert f"<style>{WORK_REPORT_CSS_PATH.read_text(encoding='utf-8')}</style>" in page
    assert "<script" not in page.lower()
    assert "/docs/assets/" not in page
    assert "site-chat" not in page
    assert "Decisions to check" in page
    record = _record(layout.root, payload["site_id"])
    assert record["site_kind"] == "report"
    assert record["title"] == title
    assert record["owner_person_id"] == "alice"
    assert record["files"] == {"index.html": hashlib.sha256(index_path.read_bytes()).hexdigest()}


def test_hostile_strings_in_a_work_report_are_escaped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _instance_layout(tmp_path)
    hostile = '<script>alert(1)</script><img src=x onerror="alert(2)">'
    stats = _work_report_stats()
    stats["run"]["title"] = "Retry </title></style>" + hostile
    stats["run"]["pr"]["url"] = "javascript:alert(3)"
    stats["narrative"]["summary"] = hostile
    stats["acceptance"][0]["evidence"] = hostile
    stats["item_list"][0]["title"] = hostile
    stats["diff"]["files_list"][0]["path"] = hostile
    issue = next(f for f in stats["review"]["findings"] if f["status"] == "issue_filed")
    issue["issue_url"] = "javascript:alert(4)"

    payload = _publish_report_as(monkeypatch, "alice", stats)
    page = Path(payload["index_path"]).read_text(encoding="utf-8")

    assert payload["status"] == "success"
    assert "<script" not in page.lower()
    assert "<img" not in page
    assert "javascript:" not in page
    assert page.count("</style>") == 1
    assert page.count("</title>") == 1
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert 'onerror=&quot;alert(2)&quot;' in page


# Work reports published from their statistics file (site_spec_path). These
# tests use the folder-rule fixture from the workspace scope tests: alice and bob
# have folders, authorization is off unless a test turns it on, and the task's
# person comes from a signed context, as in production.
people_layout = _people_layout


def _write_stats(path: Path, stats: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats if stats is not None else _work_report_stats()), encoding="utf-8")
    return path


def _publish_from(path: str | Path, **arguments) -> dict:
    from custom_tools.single_page_site_tools import publish_single_page_site

    arguments.setdefault("site_kind", "report")
    result = publish_single_page_site(site_spec_path=str(path), **arguments)
    payload = _payload(result)
    assert result["status"] == ("success" if payload["status"] == "success" else "error")
    return payload


def _nothing_published(layout: InstanceLayout) -> bool:
    return not list(layout.published_sites_dir.glob("*.json")) and not list(layout.workspaces_dir.glob("**/sites/*"))


def _other_persons_file(layout: InstanceLayout, _monkeypatch) -> Path:
    return _write_stats(layout.person_dir("bob") / "coder-critic" / "run" / "stats.json")


def _file_outside_the_instance(layout: InstanceLayout, _monkeypatch) -> Path:
    return _write_stats(layout.root.parent / "elsewhere" / "stats.json")


def _control_file(layout: InstanceLayout, _monkeypatch) -> Path:
    return _write_stats(layout.control_dir / "stats.json")


def _link_to_another_persons_file(layout: InstanceLayout, _monkeypatch) -> Path:
    link = layout.person_dir("alice") / "coder-critic" / "run" / "stats.json"
    link.parent.mkdir(parents=True)
    link.symlink_to(_other_persons_file(layout, _monkeypatch))
    return link


def _link_swapped_in_after_the_check(layout: InstanceLayout, monkeypatch) -> Path:
    runs = layout.person_dir("alice") / "coder-critic"
    _write_stats(runs / "stats.json")
    _write_stats(layout.person_dir("bob") / "coder-critic" / "stats.json")
    _swap_after_check(monkeypatch, runs, layout.person_dir("bob") / "coder-critic")
    return runs / "stats.json"


def _missing_file(layout: InstanceLayout, _monkeypatch) -> Path:
    return layout.person_dir("alice") / "coder-critic" / "run" / "stats.json"


def _folder(layout: InstanceLayout, _monkeypatch) -> Path:
    return _write_stats(layout.person_dir("alice") / "coder-critic" / "run" / "stats.json").parent


def _file_over_the_limit(layout: InstanceLayout, _monkeypatch) -> Path:
    from custom_tools.single_page_site_tools import REPORT_STATS_MAX_BYTES

    path = layout.person_dir("alice") / "coder-critic" / "run" / "stats.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b" " * (REPORT_STATS_MAX_BYTES + 1))
    return path


def _path_with_a_nul_character(_layout: InstanceLayout, _monkeypatch) -> str:
    return "coder-critic/stats\x00.json"


@pytest.mark.parametrize(
    ("place", "reason", "said"),
    [
        (_other_persons_file, PERSON_WORKSPACE_DENIED, "cannot be read"),
        (_file_outside_the_instance, WORKSPACE_PATH_DENIED, "outside this task's folders"),
        (_control_file, PROTECTED_RUNTIME_CONTROL_DENIED, "cannot be read"),
        (_link_to_another_persons_file, PERSON_WORKSPACE_DENIED, "cannot be read"),
        (_link_swapped_in_after_the_check, file_access.LINK_NOT_FOLLOWED, "link on this path is not followed"),
        (_missing_file, "file_not_found", "No statistics file is at that path"),
        (_folder, file_access.NOT_A_REGULAR_FILE, "not its folder"),
        (_file_over_the_limit, file_access.FILE_TOO_LARGE, "Statistics files can be up to 2 MB"),
        (_path_with_a_nul_character, "unreadable_spec_file", "cannot be read as a file"),
    ],
)
def test_a_statistics_file_the_task_may_not_read_is_refused_and_nothing_is_written(
    people_layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch, place, reason: str, said: str
) -> None:
    as_person(people_layout, "alice")
    path = place(people_layout, monkeypatch)

    payload = _publish_from(path)

    assert payload["status"] == "failed"
    assert (payload["failure_stage"], payload["failure_reason"]) == ("read_spec_file", reason)
    assert said in payload["message"]
    assert payload["retryable"] is False
    assert _nothing_published(people_layout)


@pytest.mark.skipif(not CEDAR_BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_a_statistics_file_in_a_folder_the_access_service_blocks_is_refused(people_layout: InstanceLayout) -> None:
    from datetime import datetime, timezone

    from access_control.entities import PersonPrincipal
    from custom_agents import folder_access
    from custom_agents.access_runtime import runtime_access
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        GrantKind,
        GrantV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    agent = task_agent(people_layout, "alice")
    agent.authorization_config = {"enabled": True, "cedar_binary_path": str(CEDAR_BINARY)}
    agent.named_agent_type = "WebResearchAgent"
    set_agent_ref(agent)
    folder_access.forget_kept_answers()
    blocked = _write_stats(people_layout.team_dir / "finance" / "stats.json")
    own = _write_stats(people_layout.person_dir("alice") / "coder-critic" / "run" / "stats.json")
    runtime_access(agent).service.grant_by_person(
        PersonPrincipal("owner-1", TEAM, ("owner",)),
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="team/finance"),
            level=AccessLevel.FULL,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id="owner-1"),
            reason="Keep finance away from research.",
            created_at_utc=datetime.now(timezone.utc),
        ),
    )

    refused = _publish_from(blocked)
    assert (refused["failure_reason"], refused["failure_stage"]) == (file_access.ACCESS_DENIED, "read_spec_file")
    # The access service decided: its block's own reason, not a check that could not run.
    assert "only a person can remove the block" in refused["message"]
    assert _nothing_published(people_layout)
    assert _publish_from(own)["status"] == "success"


def test_a_report_from_its_file_is_published_again_in_place_only_for_its_person(
    people_layout: InstanceLayout,
) -> None:
    as_person(people_layout, "alice")
    path = _write_stats(people_layout.person_dir("alice") / "coder-critic" / "run" / "stats.json")
    first = _publish_from("coder-critic/run/stats.json")
    stats = _work_report_stats()
    stats["narrative"]["summary"] = "The fix round closed the last blocking finding."
    _write_stats(path, stats)  # cct.py stats ran again after the fix round
    written = path.read_bytes()

    # The page's URL names it as well as its id does.
    updated = _publish_from("coder-critic/run/stats.json", update_site_id=first["site_url"])

    assert updated["operation"] == "updated"
    for key in ("site_id", "site_url", "index_path"):
        assert updated[key] == first[key]
    page = Path(updated["index_path"]).read_bytes()
    assert "The fix round closed the last blocking finding." in page.decode("utf-8")
    record = _record(people_layout.root, first["site_id"])
    assert record["update_count"] == 1
    assert record["files"]["index.html"] == hashlib.sha256(page).hexdigest()
    assert path.read_bytes() == written  # the statistics file is left as cct.py wrote it

    as_person(people_layout, "bob")
    stats["narrative"]["summary"] = "Bob was here."
    _write_stats(people_layout.person_dir("bob") / "coder-critic" / "run" / "stats.json", stats)
    refused = _publish_from("coder-critic/run/stats.json", update_site_id=first["site_id"])

    assert refused["failure_reason"] == "site_not_found"
    assert Path(first["index_path"]).read_bytes() == page
    assert not people_layout.person_sites_dir("bob").exists()


def _round_named_twice(stats: dict) -> None:
    stats["rounds"][0]["critic"]["items"].append("C01")


def _critique_in_many_rounds(stats: dict) -> None:
    # C17 already belongs to round cp3; each extra round names it once.
    for number in range(50):
        stats["rounds"].append(
            {**stats["rounds"][1], "key": f"cp{100 + number}", "critic": {"summary": "Again.", "items": ["C17"]}}
        )


def _round_key_twice(stats: dict) -> None:
    # Each copy would draw the plan column of the lens grid, with all its critique ids, again.
    for _ in range(300):
        stats["rounds"].append({**stats["rounds"][0], "critic": {"summary": "Again.", "items": []}})


def _intervention_in_two_rounds(stats: dict) -> None:
    stats["rounds"][0]["interventions"] = [17]  # 17 already belongs to round cp3


def _review_stage_twice(stats: dict) -> None:
    from custom_tools.work_report.render_report import upgrade

    upgraded = upgrade(stats)  # schema 2 lists its reviews
    stats.clear()
    stats.update(upgraded)
    stats["reviews"].append(dict(stats["reviews"][0]))


def _long_label_named_by_many_critiques(stats: dict) -> None:
    stats["rounds"][0]["label"] = "Plan " * 40_000
    template = stats["item_list"][1]  # rejected, so the decisions list names its round too
    for number in range(100):
        stats["item_list"].append({**template, "id": f"C{200 + number}"})  # in no round's critic.items


def _long_label_addressed_many_times(stats: dict) -> None:
    stats["rounds"][0]["label"] = "Plan " * 40_000
    stats["review"]["findings"][0]["addressed_in"] = ["plan"] * 100


def _short_label_addressed_very_many_times(stats: dict) -> None:
    # Each entry costs the file a few bytes and makes the page write the label again.
    stats["rounds"][0]["label"] = "Plan " * 20
    stats["review"]["findings"][0]["addressed_in"] = ["plan"] * 1_000


@pytest.mark.parametrize("in_team_folder", [False, True])
def test_a_statistics_file_cannot_choose_the_page_it_replaces(
    people_layout: InstanceLayout, in_team_folder: bool
) -> None:
    from custom_tools.single_page_site_tools import publish_single_page_site

    as_person(people_layout, "alice")
    guide = _payload(
        publish_single_page_site(json.dumps({"title": "Alice Guide", "steps": ["Alice only."]}), site_kind="how_to")
    )
    page = Path(guide["index_path"]).read_bytes()
    stats = _work_report_stats()
    if in_team_folder:
        # Anyone in the team can write team/; the file names alice's page by its link.
        stats["update_site_url"] = guide["site_url"]
        path = _write_stats(people_layout.team_dir / "coder-critic" / "run" / "stats.json", stats)
    else:
        stats["update_site_id"] = guide["site_id"]
        path = _write_stats(people_layout.person_dir("alice") / "coder-critic" / "run" / "stats.json", stats)

    payload = _publish_from(path)

    assert (payload["failure_stage"], payload["failure_reason"]) == ("input_validation", "update_key_in_spec_file")
    assert guide["site_id"] in payload["message"]
    assert "update_site_id parameter" in payload["message"]
    assert Path(guide["index_path"]).read_bytes() == page
    assert _record(people_layout.root, guide["site_id"])["site_kind"] == "how_to"
    assert [p.name for p in people_layout.published_sites_dir.glob("*.json")] == [f"{guide['site_id']}.json"]


def test_publish_single_page_site_with_visual_language_design_and_cover(tmp_path: Path, monkeypatch) -> None:
    """A7: generated sites accept a visual-language design with light/dark covers and local assets only."""

    from custom_tools.single_page_site_tools import publish_single_page_site

    set_agent_ref(_FakeAgent(tmp_path))
    monkeypatch.setenv("INTERNAL_WEBSITE_BASE_URL", "http://127.0.0.1:18500")
    spec = {
        "title": "System Architecture Notes",
        "summary": "Overview of durable work.",
        "design": {
            "style": "blueprint",
            "accent": "cyan",
            "cover": "aurora",
            "type": "technical",
            "layout": "wide",
        },
        "sections": [
            {"title": "Summary", "body": "Durable pull queues keep workers responsive."},
        ],
    }

    result = publish_single_page_site(json.dumps(spec), site_kind="article")
    payload = _payload(result)
    assert result["status"] == "success"
    assert payload["design"] == {
        "style": "blueprint",
        "accent": "cyan",
        "cover": "aurora",
        "type": "technical",
        "layout": "wide",
    }
    html_text = Path(payload["index_path"]).read_text(encoding="utf-8")
    assert 'data-vl-style="blueprint"' in html_text
    assert 'data-vl-accent="cyan"' in html_text
    assert 'data-vl-type="technical"' in html_text
    assert 'data-vl-layout="wide"' in html_text
    assert "/docs/assets/ua-visual-language.css" in html_text
    assert "/docs/assets/ua-runtime-theme.css" in html_text
    assert "/docs/assets/appearance.js" in html_text
    # Designed sites render their style canvas instead of the runtime polygon mesh.
    assert "/docs/assets/static-mesh.js" not in html_text
    assert "/docs/assets/metallic_mesh.js" not in html_text
    # Both light and dark aurora covers are rendered with distinct SVG filter ids.
    assert 'class="ua-vl-site-cover"' in html_text
    assert 'class="ua-vl-site-cover-light"' in html_text
    assert 'class="ua-vl-site-cover-dark"' in html_text
    filter_ids = re.findall(r'<filter id="([^"]+)"', html_text)
    assert len(filter_ids) == 2
    assert len(set(filter_ids)) == 2
    # Zero external stylesheet/font/script links.
    assert "fonts.googleapis.com" not in html_text
    assert "https://" not in html_text


def test_publish_single_page_site_with_cover_none_omits_cover_banner(tmp_path: Path, monkeypatch) -> None:
    """A7: cover='none' applies the visual-language style without rendering a cover banner."""

    from custom_tools.single_page_site_tools import publish_single_page_site

    set_agent_ref(_FakeAgent(tmp_path))
    monkeypatch.setenv("INTERNAL_WEBSITE_BASE_URL", "http://127.0.0.1:18500")
    spec = {
        "title": "Minimal Brief",
        "design": {"style": "swiss", "cover": "none"},
    }
    result = publish_single_page_site(json.dumps(spec), site_kind="article")
    payload = _payload(result)
    assert result["status"] == "success"
    html_text = Path(payload["index_path"]).read_text(encoding="utf-8")
    assert 'data-vl-style="swiss"' in html_text
    assert 'class="ua-vl-site-cover"' not in html_text


def test_publish_single_page_site_renders_all_shared_component_fixtures(tmp_path: Path, monkeypatch) -> None:
    """A3 & A7: generated sites render every shared visual-language component fixture identically to visual_language."""

    from custom_tools.single_page_site_tools import publish_single_page_site
    from visual_language import parse_yaml_subset, render_component_html

    set_agent_ref(_FakeAgent(tmp_path))
    monkeypatch.setenv("INTERNAL_WEBSITE_BASE_URL", "http://127.0.0.1:18500")

    fixtures_path = Path(__file__).resolve().parents[1] / "visual_language" / "fixtures" / "components.json"
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    valid_cases = fixtures["valid_cases"]
    assert len(valid_cases) >= 10

    # Mix both section-embedded components (data wrapper + inline fields) and top-level components.
    sections: list[dict] = []
    top_components: list[dict] = []
    expected_snippets: list[str] = []
    for index, case in enumerate(valid_cases):
        kind = case["kind"]
        parsed_data = parse_yaml_subset(case["source"])
        assert isinstance(parsed_data, dict)
        expected_html = render_component_html(kind, parsed_data)
        assert expected_html == case["expected_html"], case["id"]
        expected_snippets.append(expected_html)
        if index % 3 == 0:
            sections.append({"heading": f"Section {index}", "component": kind, "data": parsed_data})
        elif index % 3 == 1:
            sections.append({"component": kind, **parsed_data})
        else:
            top_components.append({"section_title": f"Component {index}", "component": kind, "data": parsed_data})

    # Omit design to confirm shared components work on the default runtime theme too.
    spec = {
        "title": "All Visual Language Components",
        "sections": sections,
        "components": top_components,
    }
    result = publish_single_page_site(json.dumps(spec), site_kind="article")
    payload = _payload(result)
    assert result["status"] == "success"
    assert "design" not in payload
    html_text = Path(payload["index_path"]).read_text(encoding="utf-8")
    assert 'data-vl-style=' not in html_text
    assert "/docs/assets/ua-visual-language.css" in html_text
    assert "/docs/assets/static-mesh.js" in html_text
    for expected_html in expected_snippets:
        assert expected_html in html_text
    # Ensure no raw <script> tag from fixture XSS text leaked unescaped.
    assert "<script>alert(" not in html_text


@pytest.mark.parametrize(
    ("bad_spec", "expected_reason", "expected_fragment"),
    [
        ({"title": "Bad", "design": "blueprint"}, "invalid_design", "must be a mapping"),
        ({"title": "Bad", "design": {"style": "neon-90s"}}, "invalid_design", "neon-90s"),
        ({"title": "Bad", "design": {"accent": "ultraviolet"}}, "invalid_design", "ultraviolet"),
        ({"title": "Bad", "design": {"cover": "waves"}}, "invalid_design", "waves"),
        ({"title": "Bad", "design": {"type": "comic"}}, "invalid_design", "comic"),
        ({"title": "Bad", "design": {"layout": "masonry"}}, "invalid_design", "masonry"),
        ({"title": "Bad", "design": {"css": "body{color:red}"}}, "invalid_design", "Unknown site design field"),
        (
            {"title": "Bad", "sections": [{"component": "raw_html", "data": {"body": "<script>"}}]},
            "invalid_component",
            "Unknown component",
        ),
        (
            {"title": "Bad", "sections": [{"component": "callout", "data": {"body": "Hi", "style": "color:red"}}]},
            "invalid_component",
            "Unknown field",
        ),
        (
            {"title": "Bad", "sections": [{"component": "callout", "data": {"body": "Hi"}, "extra": 1}]},
            "invalid_component",
            "Unknown field",
        ),
        (
            {
                "title": "Bad",
                "components": [{"component": "figure", "src": "javascript:alert(1)", "alt": "bad"}],
            },
            "invalid_component",
            "base64 raster data:image/ URL",
        ),
        (
            {
                "title": "Bad",
                "components": [
                    {
                        "component": "cards",
                        "items": [{"title": "Click", "body": "x", "href": "javascript:alert(1)"}],
                    }
                ],
            },
            "invalid_component",
            "safe http, https, mailto, or relative link",
        ),
        ({"title": "Bad", "components": "not-a-list"}, "invalid_component", "JSON array"),
    ],
)
def test_publish_single_page_site_refuses_invalid_design_or_component_without_writing(
    tmp_path: Path,
    monkeypatch,
    bad_spec: dict,
    expected_reason: str,
    expected_fragment: str,
) -> None:
    """A3 & A7: invalid designs and components return a plain refusal and write nothing."""

    from custom_tools.single_page_site_tools import publish_single_page_site

    set_agent_ref(_FakeAgent(tmp_path))
    monkeypatch.setenv("INTERNAL_WEBSITE_BASE_URL", "http://127.0.0.1:18500")

    result = publish_single_page_site(json.dumps(bad_spec), site_kind="article")
    payload = _payload(result)
    assert result["status"] == "error"
    assert payload["failure_stage"] == "input_validation"
    assert payload["failure_reason"] == expected_reason
    assert expected_fragment in payload["message"]
    assert not (tmp_path / "state" / "published_sites").exists() or not list(
        (tmp_path / "state" / "published_sites").glob("*.json")
    )
    assert not (tmp_path / "agents" / "sites").exists()


def test_publish_single_page_site_invalid_component_fixtures_all_refused(tmp_path: Path, monkeypatch) -> None:
    """A3: every invalid component fixture in visual_language/fixtures/components.json is refused."""

    from custom_tools.single_page_site_tools import publish_single_page_site
    from visual_language import YamlSubsetError, parse_yaml_subset

    set_agent_ref(_FakeAgent(tmp_path))
    fixtures_path = Path(__file__).resolve().parents[1] / "visual_language" / "fixtures" / "components.json"
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    checked = 0
    for case in fixtures["refused_cases"]:
        if "data" in case:
            parsed = case["data"]
        else:
            try:
                parsed = parse_yaml_subset(case["source"])
            except YamlSubsetError:
                continue
        checked += 1
        spec = {"title": "Reject", "components": [{"component": case["kind"], "data": parsed}]}
        result = publish_single_page_site(json.dumps(spec), site_kind="article")
        payload = _payload(result)
        assert result["status"] == "error", case["id"]
        assert payload["failure_reason"] == "invalid_component", case["id"]
        assert case["expect_error"] in payload["message"], case["id"]
    assert checked >= 8
    assert not (tmp_path / "agents" / "sites").exists()


def test_publish_single_page_site_docstring_and_skill_document_visual_language() -> None:
    """A7: tool description and publishing skill explain design choices and all shared components."""

    from custom_tools.single_page_site_tools import publish_single_page_site
    from visual_language import load_registry

    registry = load_registry()
    doc = str(getattr(publish_single_page_site, "__doc__", "") or "")
    skill_path = (
        Path(__file__).resolve().parents[1]
        / "custom_agents"
        / "skill_templates"
        / "publishing-and-user-guides"
        / "SKILL.md"
    )
    skill_text = skill_path.read_text(encoding="utf-8")

    for style in registry["styles"]:
        assert style in doc, f"Missing style {style} in tool docstring"
        assert style in skill_text, f"Missing style {style} in publishing skill"
    for component in registry["components"]:
        assert component in doc, f"Missing component {component} in tool docstring"
        assert component in skill_text, f"Missing component {component} in publishing skill"
    assert "report" in doc and "report" in skill_text
    assert "design" in doc and "design" in skill_text

