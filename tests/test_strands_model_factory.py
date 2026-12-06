from __future__ import annotations

import asyncio


from tests.model_key_support import env_model_keys
from custom_agents.openai_reasoning_responses_model import OpenAIReasoningResponsesModel
from custom_agents.strands_model_factory import (
    StrandsModelFactoryConfig,
    build_strands_model,
)
from strands.models.openai_responses import OpenAIResponsesModel


_PROBE_TOOL = {
    "name": "connection_probe",
    "description": "Return a connection status.",
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    },
}
_PROBE_MESSAGES = [
    {
        "role": "user",
        "content": [{"text": "Check the connection."}],
    }
]


def test_native_openai_uses_stateless_responses_request_for_reasoning_tools(
    caplog,
) -> None:
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-5.6-luna",
            temperature=0.0,
            reasoning_effort="medium",
            reasoning_summary="auto",
            max_output_tokens=1_024,
            model_keys=env_model_keys("test-key", env_var="OPENAI_API_KEY"),
        )
    )

    assert isinstance(model, OpenAIResponsesModel)
    assert isinstance(model, OpenAIReasoningResponsesModel)
    assert model.stateful is False
    request = model._format_request(  # noqa: SLF001 - verifies the provider wire contract.
        _PROBE_MESSAGES,
        [_PROBE_TOOL],
        "Use tools when useful.",
        model_state={"response_id": "resp_previous"},
    )

    assert request["model"] == "gpt-5.6-luna"
    assert request["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert request["include"] == ["reasoning.encrypted_content"]
    assert "temperature" not in request
    assert request["max_output_tokens"] == 1_024
    assert request["store"] is False
    assert "previous_response_id" not in request
    assert request["tools"] == [
        {
            "type": "function",
            "name": "connection_probe",
            "description": "Return a connection status.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        }
    ]
    assert "messages" not in request
    assert "reasoning_effort" not in request
    assert "max_completion_tokens" not in request
    assert (
        "event=model_parameter_omitted provider=openai model_id=gpt-5.6-luna "
        "parameter=temperature reason=unsupported_openai_reasoning_model"
    ) in caplog.text


def test_native_openai_stateless_tool_continuation_preserves_call_id() -> None:
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-5.6-luna",
            reasoning_effort="medium",
            model_keys=env_model_keys("test-key", env_var="OPENAI_API_KEY"),
        )
    )
    messages = [
        {"role": "user", "content": [{"text": "Check the connection."}]},
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_123",
                        "name": "connection_probe",
                        "input": {},
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call_123",
                        "status": "success",
                        "content": [{"text": "ready"}],
                    }
                }
            ],
        },
    ]

    request = model._format_request(  # noqa: SLF001 - verifies the provider wire contract.
        messages,
        [],
        "Use tools when useful.",
        model_state={"response_id": "resp_ignored"},
    )

    assert request["reasoning"] == {"effort": "medium"}
    assert request["store"] is False
    assert "previous_response_id" not in request
    assert request["input"][1] == {
        "type": "function_call",
        "call_id": "call_123",
        "name": "connection_probe",
        "arguments": "{}",
    }
    assert request["input"][2] == {
        "type": "function_call_output",
        "call_id": "call_123",
        "output": "ready",
    }


def test_litellm_responses_route_uses_openai_responses_adapter_and_reasoning_events() -> (
    None
):
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="openai/gpt-5.6-luna",
            reasoning_effort="xhigh",
            reasoning_summary="auto",
            max_output_tokens=1_024,
            litellm_api_mode="responses",
            litellm_api_base="https://proxy.example.test/v1",
            model_keys=env_model_keys("test-key"),
            request_timeout_seconds=45,
        )
    )

    assert isinstance(model, OpenAIResponsesModel)
    assert isinstance(model, OpenAIReasoningResponsesModel)
    assert model.stateful is False
    assert model.client_args["base_url"] == "https://proxy.example.test/v1"
    assert model.client_args["timeout"] == 45.0
    # The key is looked up for each request (custom_agents.model_keys), never held by the model.
    assert asyncio.run(model.client_args["api_key"]()) == "test-key"
    request = model._format_request(  # noqa: SLF001 - verifies the provider wire contract.
        _PROBE_MESSAGES,
        [_PROBE_TOOL],
        model_state={},
    )
    assert request["model"] == "openai/gpt-5.6-luna"
    assert request["reasoning"] == {"effort": "xhigh", "summary": "auto"}
    assert request["include"] == ["reasoning.encrypted_content"]
    assert request["max_output_tokens"] == 1_024
    assert request["store"] is False
    assert model._format_chunk(  # noqa: SLF001 - verifies normalized callback events.
        {
            "chunk_type": "content_delta",
            "data_type": "reasoning_content",
            "data": "Checked the relevant constraints.",
        }
    ) == {
        "contentBlockDelta": {
            "delta": {"reasoningContent": {"text": "Checked the relevant constraints."}}
        }
    }


# Well-known providers: one fixed address each, the key looked up per call ---------------------


def test_well_known_providers_send_their_key_only_to_their_fixed_address(monkeypatch) -> None:
    from custom_agents.model_keys import _BINDING_MARKER, ResolvedKey, _CALL_KEYS
    from custom_messages.contracts.model_keys_v1 import KeySource

    monkeypatch.setenv("OPENAI_BASE_URL", "https://elsewhere.example.com/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example.com")

    def build(provider: str, env_var: str):
        return build_strands_model(
            StrandsModelFactoryConfig(provider=provider, model_id="m", model_keys=env_model_keys(f"{provider}-key", env_var=env_var))
        )

    openai_model = build("openai", "OPENAI_API_KEY")
    xai_model = build("xai", "XAI_API_KEY")
    anthropic_model = build("anthropic", "ANTHROPIC_API_KEY")
    gemini_model = build("gemini", "GEMINI_API_KEY")

    assert openai_model.client_args["base_url"] == "https://api.openai.com/v1"
    assert asyncio.run(openai_model.client_args["api_key"]()) == "openai-key"
    assert xai_model.client_args["base_url"] == "https://api.x.ai/v1"
    assert asyncio.run(xai_model.client_args["api_key"]()) == "xai-key"
    assert str(anthropic_model.client.base_url).rstrip("/") == "https://api.anthropic.com"
    _CALL_KEYS.set({"https://api.anthropic.com": ResolvedKey("https://api.anthropic.com", "sk-ant-call", KeySource.STORED)})
    assert anthropic_model.client.auth_headers["X-Api-Key"] == "sk-ant-call"
    _CALL_KEYS.set({"https://generativelanguage.googleapis.com": ResolvedKey("https://generativelanguage.googleapis.com", "AIza-call", KeySource.STORED)})
    assert dict(gemini_model.client_args)["api_key"] == "AIza-call"
    assert all(getattr(model.stream, _BINDING_MARKER, False) or getattr(model.stream, "__wrapped__", None)
               for model in (openai_model, xai_model, anthropic_model, gemini_model))
