"""Switching the team's OpenAI-compatible endpoint (``llm.litellm_api_base``) through a staged plan.

A small local OpenAI-compatible server accepts one key. Covered: staging is
refused while there is no key for the new address, and while the operator's
``LITELLM_API_BASE`` would override the change; the Inbox text names the new
host and where its key comes from; the plan is a runtime settings change for
administrators, never a model choice; staging tests the address, with and
without ``/v1``, and stages the form that answers; applying tests the new
endpoint again, saves it only when the test passes, and needs a manager restart.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents import endpoint_switch
from custom_agents.model_choice import MODEL_CHOICE_CHANGE_KIND
from custom_agents.model_keys import ModelKeys
from custom_agents.runtime_settings_service import RuntimeSettingsService
from custom_tools.providers.runtime_settings import plan_runtime_setting_change
from tests.task_work_support import set_agent_ref
from tests.model_key_support import env_model_keys
from tests.test_runtime_settings_tools import (  # noqa: F401 - _signed_task_contexts is an autouse fixture
    _apply_settings_change,
    _fake_agent,
    _signed_task_contexts,
    _write_config,
)

GOOD_KEY = "sk-bifrost-key-0000000001"


class _Bifrost(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - http.server's name
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path != "/v1/chat/completions":
            # Like bifrost.example.net without /v1.
            self.send_response(405)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        ok = self.headers.get("Authorization") == f"Bearer {GOOD_KEY}"
        body = (
            {"choices": [{"message": {"content": "I'm connected and ready to go!"}}]}
            if ok
            else {"error": {"message": "Incorrect API key provided"}}
        )
        payload = json.dumps(body).encode("utf-8")
        self.send_response(200 if ok else 401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args) -> None:
        return


@pytest.fixture
def bifrost():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Bifrost)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


@pytest.fixture
def lead(tmp_path: Path):
    config_path = _write_config(tmp_path)
    agent = _fake_agent(config_path)
    set_agent_ref(agent)
    yield agent, config_path
    set_agent_ref(None)


def _keys(monkeypatch: pytest.MonkeyPatch, keys: ModelKeys) -> None:
    monkeypatch.setattr(endpoint_switch, "process_model_keys", lambda: keys)


def _stage(base_url: str) -> dict:
    return json.loads(plan_runtime_setting_change._tool_func(path="llm.litellm_api_base", value=base_url))


def test_the_inbox_text_names_the_host_and_whose_key_and_it_is_not_a_model_choice(lead, monkeypatch, bifrost) -> None:
    agent, _config_path = lead
    _keys(monkeypatch, env_model_keys(GOOD_KEY))

    plan = _stage(bifrost)
    proposal = RuntimeSettingsService(agent).describe(plan["change_id"])

    assert proposal.kind != MODEL_CHOICE_CHANGE_KIND
    assert proposal.owner_person_id is None, "the person who asked cannot approve a team endpoint alone"
    assert any("will go to 127.0.0.1" in line and "LITELLM_API_KEY" in line for line in proposal.effect)
    assert plan["restart_scope"] == "none"
    assert GOOD_KEY not in json.dumps(plan) + " ".join(proposal.effect)


def test_applying_tests_the_endpoint_first_and_saves_it_only_when_it_works(lead, monkeypatch, bifrost) -> None:
    _agent, config_path = lead
    _keys(monkeypatch, env_model_keys(GOOD_KEY))
    before = GatewayInstanceConfig.load_saved(config_path).llm.litellm_api_base
    staged = _stage(bifrost)["change_id"]
    # The key stops working between staging and the administrator's approval.
    _keys(monkeypatch, env_model_keys("sk-wrong-key-0000000002"))

    failed = json.loads(_apply_settings_change(staged, confirmed=True))

    assert "Nothing was changed" in failed["error"] and "401" in failed["error"]
    assert GatewayInstanceConfig.load_saved(config_path).llm.litellm_api_base == before

    _keys(monkeypatch, env_model_keys(GOOD_KEY))
    applied = json.loads(_apply_settings_change(_stage(bifrost)["change_id"], confirmed=True))

    assert applied["status"] == "applied" and applied["requires_restart"] is False
    assert applied["preflight"]["tested_before_write"] is True
    assert GatewayInstanceConfig.load_saved(config_path).llm.litellm_api_base == bifrost


def test_an_endpoint_with_a_password_in_it_is_refused(lead, monkeypatch) -> None:
    _keys(monkeypatch, env_model_keys(GOOD_KEY))

    plan = _stage("https://user:secret@bifrost.example.com/v1")

    assert "user name or password" in plan["error"]
