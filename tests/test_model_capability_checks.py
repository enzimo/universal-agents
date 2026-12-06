from __future__ import annotations

from types import SimpleNamespace


from custom_agents import model_capability_checks as checks


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeOpenRouterSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, *, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return _FakeResponse(self.payload)


def test_huggingface_check_without_an_account_says_so_and_never_uses_an_ambient_token(monkeypatch) -> None:
    import huggingface_hub

    monkeypatch.setenv("HF_TOKEN", "ambient-canary")
    seen = {}

    class AnonymousApi:
        def __init__(self, *, token):
            seen["token"] = token

        def model_info(self, repo_id):
            return SimpleNamespace(pipeline_tag="automatic-speech-recognition", tags=[])

    def unavailable(repo_id: str) -> checks.HubModelInfo:
        raise checks.HuggingFaceAccountUnavailable("account_link_missing")

    monkeypatch.setattr(huggingface_hub, "HfApi", AnonymousApi)
    result = checks.check_huggingface_model_capabilities("org/public-model", account_lookup=unavailable)

    assert seen["token"] is False
    assert result["supports_audio_input"] is True
    assert result["source"]["account"] == "none"
    assert any("without a Hugging Face account (account_link_missing)" in item for item in result["evidence"])


class _FakeProxySession:
    """A LiteLLM server's ``/model/info`` answer, recording the request."""

    def __init__(self, payload=None, error: Exception | None = None):
        self.payload = payload
        self.error = error
        self.calls = []

    def get(self, url, *, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "timeout": timeout})
        if self.error:
            raise self.error
        return _FakeResponse(self.payload)


_PROXY_MODELS = {
    "data": [
        {
            "model_name": "gpt-6-luna",
            "litellm_params": {"model": "openai/gpt-6-luna", "api_base": "https://upstream.example", "api_key": "sk-***"},
            "model_info": {
                "max_input_tokens": 400000,
                "max_output_tokens": 128000,
                "supports_vision": True,
                "supports_pdf_input": True,
                "supports_audio_input": False,
                "supports_reasoning": True,
                "mode": "chat",
            },
        },
        {"model_name": "cheap", "litellm_params": {"model": "deepseek/deepseek-v4.1-flash"}, "model_info": {}},
    ]
}


def test_the_litellm_server_lookup_reads_the_models_it_routes_and_never_returns_its_key() -> None:
    session = _FakeProxySession(_PROXY_MODELS)

    result = checks.check_litellm_proxy_model_info(
        "gpt-6-luna", api_base="https://litellm.example/v1/", api_key="sk-team-canary", session=session
    )

    assert session.calls[0]["url"] == "https://litellm.example/v1/model/info"
    assert session.calls[0]["headers"] == {"Authorization": "Bearer sk-team-canary"}
    assert result["status"] == "found"
    assert result["context_window_tokens"] == 400000
    assert result["supports_reasoning"] is True
    assert (result["supports_image_input"], result["supports_audio_input"], result["supports_file_input"]) == (
        True,
        False,
        True,
    )
    assert result["raw"]["routed_model"] == "openai/gpt-6-luna"
    text = str(result)
    assert "sk-team-canary" not in text and "upstream.example" not in text and "sk-***" not in text


def test_the_litellm_server_lookup_fails_without_its_key_in_the_error(caplog) -> None:
    error = RuntimeError("401 for https://litellm.example/model/info with Bearer sk-team-canary")
    result = checks.check_litellm_proxy_model_info(
        "gpt-6-luna", api_base="https://litellm.example", api_key="sk-team-canary", session=_FakeProxySession(error=error)
    )
    skipped = checks.check_litellm_proxy_model_info("gpt-6-luna", api_base="")

    assert result["status"] == "error"
    assert "sk-team-canary" not in str(result) and "sk-team-canary" not in caplog.text
    assert skipped["status"] == "skipped"


def test_the_team_leads_lookup_gives_the_litellm_server_only_for_the_litellm_provider(monkeypatch) -> None:
    import json

    from custom_tools.providers import runtime_settings

    seen = []
    monkeypatch.setattr(
        runtime_settings,
        "build_model_capability_candidates",
        lambda **kwargs: seen.append(kwargs) or {"status": "ok"},
    )
    from custom_agents import model_keys
    from tests.model_key_support import env_model_keys

    agent = SimpleNamespace(model_provider="litellm", model_id="old", litellm_api_base="https://litellm.example")
    monkeypatch.setattr(runtime_settings, "get_agent_ref", lambda: agent)
    # The endpoint's key comes from the process's model keys, never from the agent.
    monkeypatch.setattr(model_keys, "process_model_keys", lambda: env_model_keys("sk-canary"))

    through_litellm = runtime_settings.lookup_model_capability_candidates(model_id="gpt-6-luna")
    runtime_settings.lookup_model_capability_candidates(provider="gemini", model_id="gemini-3-pro")

    assert "sk-canary" not in through_litellm
    assert json.loads(through_litellm) == {"status": "ok"}
    assert (seen[0]["litellm_api_base"], seen[0]["litellm_api_key"]) == ("https://litellm.example", "sk-canary")
    assert (seen[1]["litellm_api_base"], seen[1]["litellm_api_key"]) == ("", None)
