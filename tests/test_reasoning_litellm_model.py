"""Tests for repo-owned LiteLLM reasoning-content compatibility."""

from __future__ import annotations

import logging

import pytest

from custom_agents.reasoning_litellm_model import ReasoningAwareLiteLLMModel
from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model
from custom_tools.providers.runtime_settings import (
    plan_runtime_settings_change,
)


def _tool_turn_messages(
    model_trace: str = "reason about using the tool",
    tool_use_id: str = "call_weather",
) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"reasoningText": {"text": model_trace}}},
                {
                    "toolUse": {
                        "toolUseId": tool_use_id,
                        "name": "get_weather",
                        "input": {"location": "Dallas"},
                    }
                },
            ],
        },
        {
            "role": "user",
            "content": [{"text": "continue"}],
        },
    ]


def _tool_result_message(tool_use_id: str) -> dict:
    return {
        "role": "user",
        "content": [
            {
                "toolResult": {
                    "toolUseId": tool_use_id,
                    "status": "success",
                    "content": [{"text": "tool result"}],
                }
            }
        ],
    }


def _schema_nodes(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _schema_nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _schema_nodes(child)


@pytest.mark.parametrize(
    ("model_id", "api_base"),
    [
        ("minimax/minimax-m3", "https://openrouter.ai/api/v1"),
        ("openrouter/minimax/minimax-m3", None),
    ],
)
def test_litellm_factory_uses_current_openrouter_token_parameter(
    model_id: str,
    api_base: str | None,
) -> None:
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id=model_id,
            litellm_api_base=api_base,
            max_output_tokens=321,
        )
    )

    assert model.config["params"]["max_completion_tokens"] == 321
    assert "max_tokens" not in model.config["params"]


def test_litellm_factory_keeps_legacy_token_parameter_for_generic_compatible_endpoint() -> None:
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="custom-model",
            litellm_api_base="https://llm.example.test/v1",
            max_output_tokens=321,
        )
    )

    assert model.config["params"]["max_tokens"] == 321
    assert "max_completion_tokens" not in model.config["params"]


def test_unknown_litellm_provider_drops_reasoning_without_openai_warning(caplog) -> None:
    model = ReasoningAwareLiteLLMModel(model_id="openrouter/example-model")
    caplog.set_level(logging.WARNING)

    request = model.format_request(_tool_turn_messages())

    assistant_message = request["messages"][0]
    assert "reasoning_content" not in assistant_message
    assert assistant_message["content"] == ""
    assert assistant_message["tool_calls"][0]["id"] == "call_weather"
    assert "reasoningContent is not supported" not in caplog.text


def test_direct_fireworks_api_base_rewrites_unprefixed_runtime_setting_schema() -> None:
    public_schema = plan_runtime_settings_change.tool_spec["inputSchema"]["json"]
    assert public_schema["$defs"]["RuntimeSettingChange"]["properties"]["value"] == {
        "title": "Value"
    }
    model = ReasoningAwareLiteLLMModel(
        client_args={"api_base": "https://api.fireworks.ai/inference/v1"},
        model_id="deepseek-v4-flash-0731",
    )

    request = model.format_request(
        [{"role": "user", "content": [{"text": "change runtime settings"}]}],
        tool_specs=[plan_runtime_settings_change.tool_spec],
    )

    schema = request["tools"][0]["function"]["parameters"]
    value_schema = schema["properties"]["changes"]["items"]["properties"]["value"]
    assert "$defs" not in schema
    assert value_schema["type"] == "string"
    assert "title" not in value_schema


def test_stale_deepseek_reasoning_tool_exchange_is_pruned_as_a_block() -> None:
    model = ReasoningAwareLiteLLMModel(
        model_id="parasail/deepseek-ai/DeepSeek-V4-Flash",
        reasoning_trace_retention_messages=3,
    )
    messages = [
        _tool_turn_messages("old trace", "call_old")[0],
        _tool_result_message("call_old"),
        {"role": "assistant", "content": [{"text": "Older tool result was handled."}]},
        {"role": "user", "content": [{"text": "one"}]},
        _tool_turn_messages("fresh trace", "call_fresh")[0],
        _tool_result_message("call_fresh"),
        {"role": "user", "content": [{"text": "current"}]},
    ]

    request = model.format_request(messages)

    rendered = str(request["messages"])
    assert "old trace" not in rendered
    assert "call_old" not in rendered
    assert "Older tool result was handled." in rendered
    assert request["messages"][2]["reasoning_content"] == "fresh trace"
    assert rendered.count("call_fresh") == 2


def _image_and_tool_messages() -> list[dict]:
    sample_png = b"\x89PNG\r\n\x1a\nlitellm-image"
    return [
        {
            "role": "user",
            "content": [
                {"text": "Inspect this"},
                {"image": {"format": "png", "source": {"bytes": sample_png}}},
                {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": None}},
                {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": "low"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_img_1",
                        "name": "take_screenshot",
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
                        "toolUseId": "call_img_1",
                        "status": "success",
                        "content": [
                            {"text": "captured"},
                            {"image": {"format": "png", "source": {"bytes": sample_png}}},
                            {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": "auto"}},
                        ],
                    }
                }
            ],
        },
    ]


@pytest.mark.parametrize(
    ("model_id", "api_base"),
    [
        ("openai/gpt-4o", None),
        ("gpt-5.4", None),
        ("chatgpt/gpt-5.4", None),
        ("openrouter/openai/gpt-4o:free", None),
        ("openai/gpt-sol-latest", "https://proxy.example.test/v1"),
        ("openai/gpt-4o", "https://proxy.example.test/v1"),
        ("databricks/databricks-gpt-5-4", "https://proxy.example.test/v1"),
        ("custom-openai-model", "https://api.openai.com/v1"),
    ],
)
def test_litellm_chat_defaults_image_detail_to_high_for_openai_routes_without_mutating(
    model_id: str,
    api_base: str | None,
) -> None:
    import copy
    from tests.model_key_support import env_model_keys

    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id=model_id,
            litellm_api_base=api_base,
            model_keys=env_model_keys("test-key"),
        )
    )
    messages = _image_and_tool_messages()
    snapshot = copy.deepcopy(messages)

    request = model.format_request(messages)
    assert messages == snapshot

    user_parts = request["messages"][0]["content"]
    assert user_parts[1]["image_url"]["detail"] == "high"
    assert user_parts[2]["image_url"]["detail"] == "high"
    assert user_parts[3]["image_url"]["detail"] == "low"

    # Tool-result images are split into the trailing user message with detail='high'.
    split_user_parts = request["messages"][-1]["content"]
    assert request["messages"][-1]["role"] == "user"
    assert split_user_parts[0]["image_url"]["detail"] == "high"
    assert split_user_parts[1]["image_url"]["detail"] == "auto"


@pytest.mark.parametrize(
    ("model_id", "api_base"),
    [
        ("anthropic/claude-sonnet-4-5", None),
        ("gemini/gemini-2.5-pro", None),
        ("deepseek/deepseek-reasoner", None),
        ("xai/grok-4", None),
        ("openai/qwen2.5-vl-72b", "http://vllm.local:8000/v1"),
        ("openai/gpt-oss-120b", "http://vllm.local:8000/v1"),
        ("databricks/databricks-gpt-oss-120b", "https://proxy.example.test/v1"),
    ],
)
def test_litellm_chat_keeps_non_openai_routes_unchanged(
    model_id: str,
    api_base: str | None,
) -> None:
    import copy
    from strands.models.litellm import LiteLLMModel
    from strands.models.openai import OpenAIModel
    from tests.model_key_support import env_model_keys

    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id=model_id,
            litellm_api_base=api_base,
            model_keys=env_model_keys("test-key"),
        )
    )
    messages = _image_and_tool_messages()
    snapshot = copy.deepcopy(messages)

    request = model.format_request(messages)
    assert messages == snapshot

    user_parts = request["messages"][0]["content"]
    assert user_parts[1]["image_url"]["detail"] == "auto"
    assert user_parts[2]["image_url"]["detail"] == "auto"
    assert user_parts[3]["image_url"]["detail"] == "low"

    split_user_parts = request["messages"][-1]["content"]
    assert split_user_parts[0]["image_url"]["detail"] == "auto"
    assert split_user_parts[1]["image_url"]["detail"] == "auto"

    # Strands base classes remain unpatched.
    raw_block = {"image": {"format": "png", "source": {"bytes": b"\x89PNG\r\n\x1a\nraw"}}}
    assert LiteLLMModel.format_request_message_content(raw_block)["image_url"]["detail"] == "auto"
    assert OpenAIModel.format_request_message_content(raw_block)["image_url"]["detail"] == "auto"


def test_litellm_chat_cache_point_path_clone_and_update_config_apply_openai_image_detail() -> None:
    import copy
    from strands.models.model import CacheConfig
    from custom_agents.prompt_caching import clone_model_with_cache_config

    sample_png = b"\x89PNG\r\n\x1a\ncache-image"
    messages_with_cache_point = [
        {
            "role": "user",
            "content": [
                {"image": {"format": "png", "source": {"bytes": sample_png}}},
                {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": "low"}},
                {"cachePoint": {"type": "default"}},
            ],
        }
    ]
    snapshot = copy.deepcopy(messages_with_cache_point)

    model = ReasoningAwareLiteLLMModel(
        client_args={"api_base": "https://proxy.example.test/v1", "use_litellm_proxy": True},
        model_id="openai/gpt-4o",
    )
    formatted_cache_path = model.format_request_messages(messages_with_cache_point)
    assert messages_with_cache_point == snapshot
    assert formatted_cache_path[0]["content"][0]["image_url"]["detail"] == "high"
    assert formatted_cache_path[0]["content"][1]["image_url"]["detail"] == "low"

    cloned = clone_model_with_cache_config(model, CacheConfig(cache_key="ua-cache-key"))
    formatted_clone = cloned.format_request(messages_with_cache_point)
    assert formatted_clone["messages"][0]["content"][0]["image_url"]["detail"] == "high"

    # Switching model_id via update_config dynamically updates OpenAI image-detail routing.
    model.update_config(model_id="anthropic/claude-sonnet-4-5")
    formatted_anthropic = model.format_request_messages(messages_with_cache_point)
    assert formatted_anthropic[0]["content"][0]["image_url"]["detail"] == "auto"

    model.update_config(model_id="openai/gpt-sol-latest")
    formatted_openai_again = model.format_request_messages(messages_with_cache_point)
    assert formatted_openai_again[0]["content"][0]["image_url"]["detail"] == "high"
