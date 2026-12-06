from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import requests

from tests.task_work_support import set_agent_ref


class _FakeTaskManager:
    current_task_id = "task_web_service_test"

    def get_task_info(self, task_id: str):
        return SimpleNamespace(
            meta=SimpleNamespace(conversation_id="conversation_test")
        )


class _FakeAgent:
    """An agent in single-person mode (authorization off), so only folder rules apply."""

    team_id = "team_test"
    id = "agent_web_service_test"
    named_agent_type = "WebResearchAgent"
    task_manager = _FakeTaskManager()
    authorization_config = {"enabled": False}

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = str(workspace_dir)


class _Response:
    def __init__(
        self,
        payload=None,
        *,
        text: str = "",
        status_code: int = 200,
        headers=None,
        content: bytes = b"",
        lines=None,
    ) -> None:
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.status_code = status_code
        self.headers = headers or {}
        self.content = content
        self._lines = list(lines or [])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload

    def iter_content(self, chunk_size: int):
        del chunk_size
        yield self.content

    def iter_lines(self, decode_unicode: bool = False):
        del decode_unicode
        yield from self._lines


def _payload(result):
    return json.loads(result["content"][0]["text"])


def _set_service_environment(monkeypatch) -> None:
    monkeypatch.setenv("CRAWL4AI_BASE_URL", "http://crawl4ai.test:11235")
    monkeypatch.setenv("SEARXNG_BASE_URL", "http://searxng.test:8080")
    monkeypatch.setenv("CRAWL4AI_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("SEARXNG_TIMEOUT_SECONDS", "5")


def _broker_answers(monkeypatch, tools, payload, captured=None) -> None:
    """Answer the screenshot tool's broker request (tests/test_broker_web_tools.py runs the real broker)."""

    from custom_tools.broker_web_requests import BrokerWebResponse

    def fake_send(method, url, **kwargs):
        assert (method, url) == ("POST", "http://crawl4ai.test:11235/crawl")
        if captured is not None:
            captured.update(kwargs)
        return BrokerWebResponse(http_status=200, content_type="application/json", json=payload, text="", truncated=False)

    monkeypatch.setattr(tools, "send_web_request", fake_send)


def _refuse_requests(monkeypatch, tools, message: str) -> list:
    called: list = []

    def fake_send(*args, **kwargs):
        called.append(args)
        raise AssertionError(message)

    monkeypatch.setattr(tools, "send_web_request", fake_send)
    return called


def _png_header(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", width, height)


def test_searxng_search_preserves_typed_results_and_response_metadata(
    tmp_path, monkeypatch
):
    from custom_tools import web_service_tools as tools

    set_agent_ref(_FakeAgent(tmp_path))
    _set_service_environment(monkeypatch)
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(kwargs)
        assert url == "http://searxng.test:8080/search"
        return _Response(
            {
                "query": "agent search",
                "number_of_results": 42,
                "answers": ["direct answer"],
                "corrections": ["agentic search"],
                "suggestions": ["agent search framework"],
                "infoboxes": [{"infobox": "Agent"}],
                "unresponsive_engines": [["engine-a", "timeout"]],
                "results": [
                    {
                        "title": "Image result",
                        "url": "https://example.com/image",
                        "content": "typed result",
                        "engine": "images",
                        "category": "images",
                        "template": "images.html",
                        "img_src": "https://example.com/image.png",
                        "thumbnail_src": "https://example.com/thumb.png",
                        "resolution": "1600x900",
                    }
                ],
            }
        )

    monkeypatch.setattr(tools.requests, "post", fake_post)

    result = tools.searxng(
        operation="search",
        query="agent search",
        categories="images,science",
        engines="images",
        time_range="month",
        max_results=5,
        options={"enabled_plugins": "Hash_plugin", "image_proxy": True},
    )
    payload = _payload(result)

    assert payload["status"] == "success"
    assert payload["service_reported_result_count"] == 42
    assert payload["answers"] == ["direct answer"]
    assert payload["unresponsive_engines"] == [["engine-a", "timeout"]]
    assert payload["results"][0]["details"]["img_src"].endswith("image.png")
    assert payload["results"][0]["details"]["resolution"] == "1600x900"
    assert captured["data"]["enabled_plugins"] == "Hash_plugin"
    assert captured["data"]["image_proxy"] is True
    assert Path(payload["raw_file"]).is_file()
    assert Path(payload["normalized_file"]).is_file()
    assert Path(payload["manifest"]).is_file()


FIXED_STAMP = "20261016T120000000000Z"


def test_capture_web_screenshot_rejects_credentialed_url_without_leaking_secret(
    tmp_path, monkeypatch
):
    from custom_tools import web_service_tools as tools

    set_agent_ref(_FakeAgent(tmp_path))
    _set_service_environment(monkeypatch)

    payload = _payload(
        tools.capture_web_screenshot(
            url="https://user:secret@example.com/", width_px=800, height_px=600
        )
    )

    assert payload["failure_reason"] == "invalid_url"
    manifest_text = Path(payload["artifact_dir"], "manifest.json").read_text(
        encoding="utf-8"
    )
    assert "secret" not in manifest_text
    assert "user" not in Path(payload["artifact_dir"]).name
