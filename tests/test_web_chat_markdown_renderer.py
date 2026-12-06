from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_ASSET = REPO_ROOT / "assistant_gateway" / "onboarding_web" / "assets" / "chat_markdown.js"


def _render_markdown(markdown: str) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to execute the Web Chat markdown renderer")

    script = """
const fs = require("fs");
const vm = require("vm");

const source = fs.readFileSync(process.argv[1], "utf8");
const input = fs.readFileSync(0, "utf8");
const sandbox = {};
vm.createContext(sandbox);
vm.runInContext(source, sandbox, { filename: "chat_markdown.js" });
process.stdout.write(sandbox.UAWebChatMarkdown.render(input));
"""
    result = subprocess.run(
        [node, "-e", script, str(MARKDOWN_ASSET)],
        input=markdown,
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout


@pytest.mark.parametrize("destination", ["//example.com", "/\\example.com", "javascript:alert(1)"])
def test_relative_navigation_does_not_allow_unsafe_link_forms(destination: str) -> None:
    assert '<a href=' not in _render_markdown(f"[Review]({destination})")


def test_web_chat_markdown_renderer_renders_tables_and_escapes_html() -> None:
    html = _render_markdown(
        """Here's the team in table format:

| Agent | What <script>It</script> Does |
|---|---|
| **WebResearchAgent** | Web search, [docs](https://example.com), and `code` |
| CodeWritingAgent | Write/modify code |

Raw <b>html</b>
"""
    )

    assert '<div class="message-table-wrap"><table>' in html
    assert '<th scope="col">Agent</th>' in html
    assert "What &lt;script&gt;It&lt;/script&gt; Does" in html
    assert "<strong>WebResearchAgent</strong>" in html
    assert '<a href="https://example.com" target="_blank" rel="noreferrer">docs</a>' in html
    assert "<code>code</code>" in html
    assert "| Agent |" not in html
    assert "<script>" not in html
    assert "<b>" not in html
    assert "Raw &lt;b&gt;html&lt;/b&gt;" in html
