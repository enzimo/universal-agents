"""Regression tests for defects found in an audit of the agent command, file and web tools (custom_tools).

Each test but one failed before its fix (the one that passed checks that well-formed pages read as before):

- a command that was stopped (timeout or task stop) kept its tool call waiting
  for as long as a process it had moved out of its process group held the
  output pipes (``custom_tools.shell_execution.run_process``);
- ``web_artifact_inspect`` took time quadratic in the size of a saved page
  with unclosed markup, inside regular expression calls that keep every other
  thread of the process waiting (``custom_tools.web_research_artifact_tools``);
- ``file_read`` and the Python environment tool read files of any size whole
  into the process every person's work shares (``custom_tools.file_access``,
  ``custom_tools.non_interactive_file_tools``, ``custom_tools.python_env_tool``);
- a ``cd`` inside a longer command (``cd build && make``) gave every later
  command of the same ``shell`` call a working folder that does not exist
  (``custom_tools.non_interactive_shell``).
"""

from __future__ import annotations

import json
import logging
import os
import select
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from custom_tools import file_access
from custom_tools.shell_execution import ProcessRequest, run_process
from tests.task_work_support import set_agent_ref
from tests.test_web_research_artifact_tools import _FakeAgent, _task_research_dir
from tests.test_workspace_scope_policy import as_person
from tests.test_workspace_scope_policy import layout as _scope_layout
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.ports.folder_sandbox import PathPolicyError

layout = _scope_layout  # an instance layout with alice and bob, as tests/test_file_access.py uses

# How long the process a test command leaves behind keeps the output pipes open.
_DETACHED_LIFETIME_SECONDS = 20.0
# A stopped command must return well before that process ends.
_RETURN_WITHIN_SECONDS = 10.0
needs_detaching = pytest.mark.skipif(
    not (hasattr(os, "fork") and hasattr(os, "setsid") and hasattr(select, "poll")),
    reason="needs fork, setsid and poll",
)


def _detaching_command(pid_file: Path) -> tuple[str, ...]:
    """A command whose child leaves the process group (as a daemon does) and keeps the output pipes."""

    script = (
        "import os, sys, time\n"
        "sys.stdout.write('started\\n'); sys.stdout.flush()\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        f"    open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        f"    time.sleep({_DETACHED_LIFETIME_SECONDS})\n"
        "    os._exit(0)\n"
        "time.sleep(60)\n"
    )
    return (sys.executable, "-c", script)


def _end_detached_process(pid_file: Path) -> None:
    try:
        os.kill(int(pid_file.read_text()), signal.SIGKILL)
    except (OSError, ValueError):
        pass  # it never started, or it already ended


@needs_detaching
@pytest.mark.parametrize("stopped_by", ["timeout", "cancelled"])
def test_a_stopped_command_returns_although_a_detached_process_holds_its_output(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, stopped_by: str
) -> None:
    pid_file = tmp_path / "detached.pid"
    cancel = threading.Event()
    if stopped_by == "cancelled":
        timer = threading.Timer(1.0, cancel.set)
        timer.start()
    caplog.set_level(logging.WARNING, logger="custom_tools.shell_execution")
    started = time.monotonic()
    try:
        result = run_process(
            ProcessRequest(
                argv=_detaching_command(pid_file),
                cwd=str(tmp_path),
                env=dict(os.environ),
                timeout_seconds=1.0 if stopped_by == "timeout" else None,
            ),
            cancel_event=cancel,
        )
        elapsed = time.monotonic() - started
    finally:
        cancel.set()
        _end_detached_process(pid_file)

    assert elapsed < _RETURN_WITHIN_SECONDS, f"the call waited {elapsed:.1f}s for a process outside the group"
    assert result.termination_reason == stopped_by
    assert result.exit_code == (124 if stopped_by == "timeout" else 130)
    # What the command printed before it was stopped is kept.
    assert result.stdout == "started\n"
    assert "event=process_output_abandoned" in caplog.text
    # Its readers ended, so nothing keeps the closed pipes or a thread behind.
    assert not [thread.name for thread in threading.enumerate() if thread.name.startswith("process-output:")]


# Saved pages are untrusted. Each of these took 7 to 13 CPU seconds with the
# earlier regular expressions (measured at these sizes) and takes a few
# milliseconds now; twice the size took four times as long.
_UNCLOSED_MARKUP = {
    "stray_less_than": ("extract_text", "page.html", lambda: "<" * 150_000),
    "unclosed_links": ("extract_links", "page.html", lambda: "<a>" * 30_000),
    "unclosed_sitemap_locations": ("extract_sitemap_urls", "sitemap.xml", lambda: "<loc>" * 18_000),
    "unclosed_headings": ("preview", "page.html", lambda: "<h1>" * 25_000),
    "blanks_in_a_link_address": ("extract_markdown", "page.html", lambda: '<a href="x' + " " * 110_000 + 'y">t</a>'),
    "attribute_name_run": ("extract_links", "page.html", lambda: "<a " + "a-" * 24_000 + "></a>"),
}
_MARKUP_CPU_SECONDS = 2.0


@pytest.fixture
def research_layout(tmp_path: Path):
    research_layout = InstanceLayout.at(tmp_path / "instance")
    research_layout.ensure_directories()
    yield research_layout
    set_agent_ref(None)


@pytest.mark.parametrize("case", sorted(_UNCLOSED_MARKUP))
def test_web_artifact_inspect_reads_unclosed_markup_in_time_proportional_to_its_size(
    research_layout: InstanceLayout, case: str
) -> None:
    from custom_tools.web_research_artifact_tools import web_artifact_inspect

    action, filename, content = _UNCLOSED_MARKUP[case]
    set_agent_ref(_FakeAgent(research_layout))
    artifact = _task_research_dir(research_layout) / "artifact" / filename
    artifact.parent.mkdir(parents=True)
    artifact.write_text(content(), encoding="utf-8")

    # CPU time of this thread: other work on the machine does not count.
    started = time.thread_time()
    result = web_artifact_inspect(str(artifact), action=action)
    used = time.thread_time() - started

    assert json.loads(result["content"][0]["text"])["status"] == "success"
    assert used < _MARKUP_CPU_SECONDS, f"{action} took {used:.1f} CPU seconds on {case}"


def test_web_artifact_inspect_still_extracts_well_formed_markup(research_layout: InstanceLayout) -> None:
    """The scanners that replaced the regular expressions find the same things in an ordinary page."""

    from custom_tools.web_research_artifact_tools import web_artifact_inspect

    set_agent_ref(_FakeAgent(research_layout))
    folder = _task_research_dir(research_layout) / "artifact"
    folder.mkdir(parents=True)
    page = folder / "page.html"
    page.write_text(
        "<html><head><TITLE lang='en'>Field &amp; Stream</TITLE>"
        '<meta name="description" content="A page">'
        "<style>p { color: red }</style><script>var a = '<a href=\"/hidden\">no</a>';</script></head>"
        "<body><h1 class='top'>First</h1><address>Elm Street</address>"
        '<p>Read <A HREF="/docs" data-kind="internal">the <b>docs</b></A> or <a href="#top">jump</a>.</p>'
        "<h2>Second</h2><img src='/logo.png'><p>2 > 1 and <> stays</p></body></html>",
        encoding="utf-8",
    )
    sitemap = folder / "sitemap.xml"
    sitemap.write_text(
        "<urlset><url><loc> https://example.com/a </loc><lastmod>2026-01-02</lastmod></url>"
        "<URL><LOC>https://example.com/b</LOC><priority>0.5</priority></URL></urlset>",
        encoding="utf-8",
    )

    def inspect(path: Path, action: str) -> dict:
        return json.loads(
            web_artifact_inspect(str(path), action=action, base_url="https://example.com/")["content"][0]["text"]
        )

    preview = inspect(page, "preview")
    assert (preview["title"], preview["description"]) == ("Field & Stream", "A page")
    assert preview["headings"] == [{"level": 1, "text": "First"}, {"level": 2, "text": "Second"}]
    text = inspect(page, "extract_text")["text"]
    assert "Read the docs or jump ." in text and "2 > 1 and <> stays" in text
    assert "color: red" not in text and "hidden" not in text
    links = inspect(page, "extract_links")["items"]
    assert [(link["absolute_url"], link["text"]) for link in links] == [
        ("https://example.com/hidden", "no"),  # the regular expressions read links inside scripts too
        ("https://example.com/docs", "the docs"),
        ("https://example.com/logo.png", ""),
    ]
    assert inspect(sitemap, "extract_sitemap_urls")["items"] == [
        {"url": "https://example.com/a", "lastmod": "2026-01-02", "changefreq": "", "priority": ""},
        {"url": "https://example.com/b", "lastmod": "", "changefreq": "", "priority": "0.5"},
    ]


def test_file_read_refuses_a_file_over_its_size_limit(layout: InstanceLayout) -> None:
    from custom_tools.non_interactive_file_tools import FILE_READ_MAX_BYTES, file_read

    as_person(layout, "alice")
    huge = layout.person_dir("alice") / "huge.log"
    huge.touch()
    os.truncate(huge, FILE_READ_MAX_BYTES + 1)  # sparse: no disk is used, as agents' code can do

    result = file_read(path="huge.log")

    assert (result["status"], result["reason_code"]) == ("error", file_access.FILE_TOO_LARGE)
    assert "32 MB" in result["content"][0]["text"] and "head" in result["content"][0]["text"]
    assert file_read(path="notes.txt")["content"][0]["text"].endswith("alice")


def test_a_whole_file_read_without_a_named_limit_still_has_one(layout: InstanceLayout, monkeypatch) -> None:
    as_person(layout, "alice")
    monkeypatch.setattr(file_access, "MAX_READ_BYTES", 64, raising=False)
    (layout.person_dir("alice") / "over.bin").write_bytes(b"x" * 65)
    (layout.person_dir("alice") / "at.bin").write_bytes(b"x" * 64)

    with pytest.raises(PathPolicyError) as refused:
        file_access.read_bytes("over.bin")

    assert refused.value.reason_code == file_access.FILE_TOO_LARGE
    assert file_access.read_bytes("at.bin")[1] == b"x" * 64
    # A caller's own limit still decides, in both directions.
    assert file_access.read_bytes("over.bin", max_bytes=65)[1] == b"x" * 65


def test_the_python_environment_tool_reads_its_files_with_a_size_limit(layout: InstanceLayout) -> None:
    from custom_tools import python_env_tool

    as_person(layout, "alice")
    env_dir = layout.person_dir("alice") / "python_envs" / "demo"
    (env_dir / "src").mkdir(parents=True)
    manifest_limit = 1024 * 1024
    (env_dir / "manifest.json").write_text(json.dumps({"env_name": "demo", "pad": "x" * manifest_limit}))
    source = env_dir / "src" / "main.py"
    source.write_text("x = 1\n" + "#" * (4 * 1024 * 1024))

    # An oversized manifest is not loaded: the tool goes on as with none.
    assert python_env_tool._load_manifest(env_dir) == {}
    with pytest.raises(PathPolicyError) as refused:
        python_env_tool._inspect_file_if_python(source, env_dir)
    assert refused.value.reason_code == file_access.FILE_TOO_LARGE

    (env_dir / "manifest.json").write_text(json.dumps({"env_name": "demo"}))
    source.write_text("x = 1\n")
    assert python_env_tool._load_manifest(env_dir) == {"env_name": "demo"}
    assert python_env_tool._inspect_file_if_python(source, env_dir)["status"] == "ok"


def test_a_cd_inside_a_longer_command_does_not_move_the_following_commands(tmp_path: Path, monkeypatch) -> None:
    import custom_tools.non_interactive_shell as shell_module

    started_in: list[str] = []

    def record(command, *, default_work_dir: str, **_ignored):
        started_in.append(default_work_dir)
        return {"command": str(command), "status": "success", "exit_code": 0, "output": "", "error": ""}

    monkeypatch.setattr(shell_module, "_execute_single_command", record)
    home = tmp_path.resolve()

    shell_module._execute_commands(
        ["cd build && make", "ls", "cd build; ls", "pwd", 'cd "my dir"', "pwd", "cd build", "pwd"],
        parallel=False,
        ignore_errors=False,
        work_dir=str(home),
        timeout=5,
    )

    assert started_in == [
        str(home),
        str(home),  # not "<home>/build && make", which does not exist
        str(home),
        str(home),
        str(home),
        str(home / "my dir"),  # the quotes are the shell's, not part of the name
        str(home / "my dir"),
        str(home / "my dir" / "build"),  # a command that is only "cd <folder>" still moves the next ones
    ]
